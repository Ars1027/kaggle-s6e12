"""Five- and ten-fold conditional field models and final logistic stack."""

import gc
import hashlib
import inspect
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Lock
from zipfile import ZipFile, is_zipfile

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEEDS = (907, 6907)
EPOCHS, BATCH, WIDTH, LAYERS, EXTRA_ORDERS = 20, 1024, 192, 4, 12
SEED = 42


def meta(z, u, y, fold, ridge, solver="newton-cholesky"):
    # 每折单独标准化。五次拟合分别产生留出折预测和测试概率。
    out = np.zeros(len(y))
    test = np.zeros(len(u))
    kw = (
        {"alpha": ridge}
        if "alpha" in inspect.signature(LogisticRegression).parameters
        else {"C": 1 / ridge}
    )
    for k in range(5):
        fit = fold != k
        a = z[fit]
        mu, sd = a.mean(0), np.maximum(a.std(0), 1e-6)
        clf = LogisticRegression(solver=solver, tol=1e-8, max_iter=800, **kw)
        clf.fit((a - mu) / sd, y[fit])
        out[~fit] = clf.predict_proba((z[~fit] - mu) / sd)[:, 1]
        test += clf.predict_proba((u - mu) / sd)[:, 1] / 5
    return out, test


def subdivide(y, fold):
    # 每个原五折的验证集再分两半。1/10 的留出行从未参与它的模型训练。
    fine = np.full(len(y), -1, dtype=np.int8)
    for k in range(5):
        ids = np.flatnonzero(fold == k)
        for j, (_, v) in enumerate(
            StratifiedKFold(2, shuffle=True, random_state=704 + k).split(ids, y[ids])
        ):
            fine[ids[v]] = 2 * k + j
    assert np.array_equal(fine // 2, fold) and len(np.unique(fine)) == 10
    return fine


def tokens(x, fit):
    codes, groups = [], []

    def add(col):
        # 未见值用额外编号；取值过多时只用拟合行给出分位点。
        vocab = pd.Index(pd.unique(col[fit]))
        if len(vocab) > 255:
            cuts = np.unique(np.quantile(col[fit], np.arange(1, 255) / 255))
            v = np.searchsorted(cuts, col)
        else:
            v = vocab.get_indexer(col) + 1
        codes.append(v.astype(np.int16))

    for name in x:
        start = len(codes)
        if not pd.api.types.is_numeric_dtype(x[name]) or pd.api.types.is_bool_dtype(
            x[name]
        ):
            add(x[name].astype("string").fillna("?").to_numpy())
        else:
            v = x[name].to_numpy(float)
            v = np.where(np.isfinite(v), v, np.nanmedian(v[fit]))
            if name == "monthly_income":
                i = np.rint(v).astype(np.int64)
                add(i // 100)
                add(i % 100)
            elif np.any(np.abs(v[fit] - np.rint(v[fit])) > 1e-6):
                q = (
                    10
                    if np.allclose(v[fit] * 10, np.rint(v[fit] * 10), rtol=0, atol=1e-5)
                    else 100
                )
                i = np.rint(v * q).astype(np.int64)
                add(i // q)
                add(i % q)
            else:
                add(v)
        groups.append(list(range(start, len(codes))))
    return np.stack(codes, axis=1), groups


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d, bias=False))
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d)
        )

    def forward(self, x):
        b, length, d = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, length, 3, d // 32, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(att.transpose(1, 2).reshape(b, length, d))
        return x + self.mlp(x)


class FieldModel(nn.Module):
    def __init__(self, n, width, layers):
        super().__init__()
        self.value = nn.Embedding(256 * n + 2, width)
        self.field = nn.Embedding(n, width)
        self.net = nn.Sequential(
            *[Block(width) for _ in range(layers)],
            nn.LayerNorm(width),
            nn.Linear(width, 256),
        )
        nn.init.normal_(self.field.weight, std=0.1)
        nn.init.normal_(self.value.weight, std=0.1)

    def forward(self, rows, order, label):
        # 在位置 j 只输入前一字段值和当前字段名，因果注意力屏蔽未来。
        target = rows.gather(1, order)
        prev = torch.cat([label[:, None], 2 + 256 * order[:, :-1] + target[:, :-1]], 1)
        h = self.field(order) + self.value(prev)
        logits = self.net(h)
        return F.cross_entropy(
            logits.flatten(0, 1), target.flatten(), reduction="none"
        ).view_as(target)


_init_guard = Lock()


def init_model(n, seed, width, layers):
    # 各 GPU 线程独立设定训练种子，CPU 参数初始化串行完成。
    with _init_guard:
        torch.random.default_generator.manual_seed(seed)
        net = FieldModel(n, width, layers)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)
    return net.to(DEVICE)


def orders(groups, seed):
    rng = np.random.default_rng(seed)
    natural = np.arange(len(groups))
    seq = [natural, natural[::-1]] + [rng.permutation(natural) for _ in range(2)]
    seq += [rng.permutation(natural) for _ in range(128)]
    return torch.tensor(
        [[j for i in order for j in groups[i]] for order in seq],
        device=DEVICE,
        dtype=torch.long,
    )


@torch.no_grad()
def likelihood(net, rows, perms, prior):
    net.eval()
    pieces = []
    for data in rows.split(BATCH // 2):
        both = data.repeat(2, 1)
        hypotheses = torch.arange(2, device=DEVICE).repeat_interleave(len(data))
        scores = []
        for perm in perms[: 4 + EXTRA_ORDERS]:
            with torch.autocast("cuda", enabled=DEVICE == "cuda", dtype=torch.float16):
                loss = net(both, perm.expand(len(both), -1), hypotheses)
            no, yes = loss.float().sum(1).chunk(2)
            scores.append(no - yes)
        scores = torch.stack(scores)
        pieces.append(
            torch.stack([scores[:4].mean(0), scores[4:].mean(0)], dim=1).cpu()
        )
    return expit(np.clip(torch.cat(pieces).numpy().astype(float) + prior, -20, 20))


def generative(x, y, fit, val, k, base_seed):
    # 训练仅使用 fit 的标签。验证和测试分别假设 Yes 与 No 计算似然比。
    seed = base_seed + k // 2  # 两个子折使用与各自原五折相对应的初始化
    a, groups = tokens(x, fit)
    data = torch.as_tensor(a, device=DEVICE, dtype=torch.long)
    rows = data[torch.as_tensor(fit, device=DEVICE)]
    labels = torch.as_tensor(y[fit], device=DEVICE, dtype=torch.long)
    perms = orders(groups, SEED)
    model = init_model(data.size(1), seed, WIDTH, LAYERS)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.02, fused=DEVICE == "cuda"
    )
    steps = (len(fit) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.001,
        epochs=EPOCHS,
        steps_per_epoch=steps,
        pct_start=0.10,
        div_factor=10,
        final_div_factor=100,
    )
    scale = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    print("字段 token 数", a.shape[1], "每轮批次", steps, flush=True)
    for epoch in range(EPOCHS):
        model.train()
        total = torch.zeros((), device=DEVICE)
        for idx in torch.randperm(len(fit), device=DEVICE).split(BATCH):
            fixed = torch.randint(4, (len(idx),), device=DEVICE)
            random_order = torch.randint(4, len(perms), (len(idx),), device=DEVICE)
            order = perms[
                torch.where(
                    torch.rand(len(idx), device=DEVICE) < 0.5, fixed, random_order
                )
            ]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=DEVICE == "cuda", dtype=torch.float16):
                loss = model(rows[idx], order, labels[idx]).mean()
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale.step(opt)
            scale.update()
            schedule.step()
            total += loss.detach()
        avg = total.item() / steps
        if not np.isfinite(avg):
            raise FloatingPointError("生成模型损失异常")
        print(
            f"seed {base_seed} fold {k} epoch {epoch + 1}/{EPOCHS} loss {avg:.5f}",
            flush=True,
        )
    prior = logit(y[fit].mean())
    return (
        likelihood(model, data[torch.as_tensor(val, device=DEVICE)], perms, prior),
        likelihood(model, data[len(y) :], perms, prior),
    )


# %% 双卡调度和按折续跑
def run_seed(x, y, fine, base_seed, out, root):
    folder = out / "team-v8-cache"
    folder.mkdir(parents=True, exist_ok=True)
    config = ("v8.1", SEED, EPOCHS, BATCH, WIDTH, LAYERS, EXTRA_ORDERS, list(x.columns))
    tag = hashlib.sha256(
        repr(config).encode() + fine.tobytes() + y.tobytes()
    ).hexdigest()[:16]
    paths = [folder / f"v8_{base_seed}_{k}_{tag}.npz" for k in range(10)]
    wanted = {p.name for p in paths}
    sources = {p.name: p for p in root.rglob("v8_*.npz") if p.name in wanted}
    for p in root.rglob("*.zip"):
        if not is_zipfile(p):
            continue
        with ZipFile(p) as z:
            for item in z.namelist():
                key = Path(item).name
                if key in wanted:
                    sources.setdefault(key, (p, item))

    def check(v, t, idx):
        if v.shape != (len(idx), 2) or t.shape != (len(x) - len(y), 2):
            raise ValueError("V8 缓存形状错误")
        if not all(
            np.isfinite(a).all()
            and a.min() >= 0
            and a.max() <= 1
            and (np.ptp(a, axis=0) > 0).all()
            for a in (v, t)
        ):
            raise ValueError("V8 概率异常")

    def read(src, idx):
        if isinstance(src, tuple):
            with ZipFile(src[0]) as z:
                src = BytesIO(z.read(src[1]))
        with np.load(src, allow_pickle=False) as f:
            if not np.array_equal(f["rows"], idx):
                raise ValueError("V8 缓存折号不符")
            v, t = f["valid"], f["test"]
        check(v, t, idx)
        return v, t

    def write(path, idx, v, t):
        check(v, t, idx)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, rows=idx, valid=v, test=t)
        tmp.replace(path)

    queue = Queue()
    for k, path in enumerate(paths):
        idx = np.flatnonzero(fine == k)
        src = path if path.is_file() else sources.get(path.name)
        if src is None:
            queue.put(k)
        else:
            v, t = read(src, idx)
            if src != path:
                write(path, idx, v, t)
    n_gpu = min(2, torch.cuda.device_count()) if DEVICE == "cuda" else 0
    print(
        f"种子 {base_seed} 已核验 {10 - queue.qsize()}/10 | 待训练 {queue.qsize()} | GPU {n_gpu}",
        flush=True,
    )
    if not queue.empty() and len(y) > 100000 and not n_gpu:
        raise RuntimeError("请打开 GPU 并从头运行。已保存的 V8 缓存会复用。")

    def worker(i):
        with torch.cuda.device(i) if n_gpu else nullcontext():
            while True:
                try:
                    k = queue.get_nowait()
                except Empty:
                    break
                start = time.time()
                print(f"设备 {i} 开始 seed {base_seed} fold {k}", flush=True)
                fit, val = np.flatnonzero(fine != k), np.flatnonzero(fine == k)
                v, t = generative(x, y, fit, val, k, base_seed)
                write(paths[k], val, v, t)
                print(
                    f"seed {base_seed} fold {k} 固定 / 混合 AUC",
                    [round(auc(y[val], a), 8) for a in v.T],
                    f"耗时 {time.time() - start:.0f}s",
                    flush=True,
                )
                del v, t
                gc.collect()

    if n_gpu < 2:
        worker(0)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(worker, i) for i in range(n_gpu)]
            for job in jobs:
                job.result()
    oof = np.full((len(y), 2), np.nan)
    test = np.zeros((len(x) - len(y), 2))
    for k, path in enumerate(paths):
        val = np.flatnonzero(fine == k)
        v, t = read(path, val)
        oof[val] = v
        test += t / 10
    assert np.isfinite(oof).all()
    print(
        "十折完成", base_seed, "固定 / 混合 OOF", [round(auc(y, a), 8) for a in oof.T]
    )
    return oof, test
