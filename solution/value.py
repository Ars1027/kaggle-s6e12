"""ValueNet (original and focused encodings) and the V6 recurrent model."""

from threading import Lock

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.model_selection import KFold
from torch import nn
from torch.nn import functional as F

from .field import DEVICE

REPLICAS = 3
VALUE_EPOCHS = 5
SEQ_EPOCHS = 16
D = 192
SEQ_BATCH = 1024
SEQ_ORDERS = 6

PAIRS = [
    ("engagement_score", "performance_rating"),
    ("engagement_score", "manager_support_score"),
    ("engagement_score", "salary_hike_pct"),
    ("engagement_score", "years_at_company"),
    ("engagement_score", "work_mode"),
    ("burnout_score", "work_mode"),
    ("engagement_score", "uses_ai_tools"),
    ("perceived_ai_job_risk", "education_level"),
]
# 第六轮训练折内拟合、验证折统计的单字段交叉熵审计。
CORE = (
    "engagement_score",
    "burnout_score",
    "work_life_balance_score",
    "manager_support_score",
)
POSITIVE = CORE + ("monthly_income", "years_since_promotion", "overtime_hours_per_week")
COARSE_ONLY = ("salary_hike_pct", "years_at_company")
CONTEXT = [
    ("engagement_score", "performance_rating"),
    ("engagement_score", "work_mode"),
    ("burnout_score", "work_mode"),
    ("burnout_score", "overtime_hours_per_week"),
    ("work_life_balance_score", "work_mode"),
    ("work_life_balance_score", "overtime_hours_per_week"),
    ("manager_support_score", "engagement_score"),
    ("manager_support_score", "performance_rating"),
]
_guard = Lock()


def init(seed, make):
    with _guard:
        torch.random.default_generator.manual_seed(seed)
        m = make()
    if DEVICE == "cuda":
        torch.cuda.manual_seed(seed)
    return m.to(DEVICE)


def numeric(col, fit):
    v = col.to_numpy(dtype=np.float64)
    finite = v[fit][np.isfinite(v[fit])]
    return np.where(np.isfinite(v), v, np.median(finite) if len(finite) else 0.0)


def codefit(v, fit):
    # 所有未知键指向 0。训练字典不含验证行。
    return (pd.Index(pd.unique(v[fit])).get_indexer(v) + 1).astype(np.int32)


def value_matrices(x, y, fit, val, k, need):
    # 为外折训练行再做五折编码。每个内折都只用另四折的标签。
    splits = [
        (fit[i], fit[j])
        for i, j in KFold(5, shuffle=True, random_state=631 + k).split(fit)
    ]
    splits.append((fit, np.r_[val, np.arange(len(y), len(x))]))
    continuous = []
    categorical = []
    offsets = 0
    keys = {}
    raw_codes = {}
    marginal = {}
    coarse_ids = {}
    suppress = []
    extra = []
    embeddings = []

    def category(c):
        nonlocal offsets
        categorical.append(c + offsets)
        offsets += int(c.max()) + 1

    def smooth(c, parent=None, strength=75):
        out = np.empty(len(x), dtype=np.float32)
        size = int(c.max()) + 1
        for tr, va in splits:
            ids = c[tr]
            counts = np.bincount(ids, minlength=size)
            hits = np.bincount(ids, weights=y[tr], minlength=size)
            prior = y[tr].mean() if parent is None else parent[va]
            out[va] = (hits[c[va]] + strength * prior) / (counts[c[va]] + strength)
        return out

    def odds(p):
        return logit(np.clip(p, 1e-5, 1 - 1e-5))

    for name in x:
        col = x[name]
        is_num = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(
            col
        )
        if not is_num:
            v = col.astype("string").fillna("?").to_numpy()
            code = codefit(v, fit)
            keys[name] = code
            category(code)
            marginal[name] = smooth(code)
            continuous.append(odds(marginal[name]))
            coarse_ids[name] = code
            continue
        v = numeric(col, fit)
        continuous.append(v.astype(np.float32))
        code = codefit(v, fit)
        fractional = np.max(abs(v[fit] - np.rint(v[fit]))) > 1e-5
        if name == "monthly_income" or fractional or code.max() > 128:
            if name == "monthly_income":
                coarse = np.rint(v).astype(np.int64) // 100
                tail = np.rint(v).astype(np.int64) % 100
            elif fractional:
                scale = (
                    10
                    if np.max(abs(v[fit] * 10 - np.rint(v[fit] * 10))) < 1e-5
                    else 100
                )
                scaled = np.rint(v * scale).astype(np.int64)
                coarse, tail = scaled // scale, scaled % scale
            else:
                coarse = np.floor(v / 10)
                tail = np.rint(v).astype(np.int64) % 10
            major, minor = codefit(coarse, fit), codefit(tail, fit)
            category(major)
            category(minor)
            parent = smooth(major)
            exact = smooth(code, parent, 120)
            continuous.extend(
                [
                    odds(parent),
                    odds(smooth(minor)),
                    odds(exact),
                    odds(exact) - odds(parent),
                ]
            )
            if name in COARSE_ONLY:
                suppress.extend([len(continuous) - 2, len(continuous) - 1])
            marginal[name] = exact
            coarse_ids[name] = major
            if name in POSITIVE:
                # 用相同内折的两级收缩编码，罕见值更多依赖粗组。
                extra.append(
                    odds(smooth(code, parent, 35 if name in CORE else 260))
                    - odds(parent)
                )
                if name in CORE and code.max() <= 256:
                    embeddings.append(code)
        else:
            category(code)
            marginal[name] = smooth(code)
            continuous.append(odds(marginal[name]))
            coarse_ids[name] = code
        raw_codes[name] = code
        if code.max() > 128:
            cuts = np.unique(np.quantile(v[fit], np.arange(1, 41) / 40))
            keys[name] = np.searchsorted(cuts, v).astype(np.int32) + 1
        else:
            keys[name] = code
    for left, right in PAIRS:
        if left in keys and right in keys:
            c = keys[left].astype(np.int64) * (int(keys[right].max()) + 1) + keys[right]
            c = codefit(c, fit)
            continuous.append(odds(smooth(c, strength=180)))

    def scaled(cols):
        matrix = np.column_stack(cols).astype(np.float32, copy=False)
        # 分块求均值和方差，避免在双卡并行时复制整张矩阵。
        for start in range(0, matrix.shape[1], 16):
            part = matrix[:, start : start + 16]
            block = part[fit]
            mu = block.mean(0, dtype=np.float64)
            sd = np.maximum(block.std(0, dtype=np.float64), 1e-4)
            part -= mu
            part /= sd
        np.clip(matrix, -5, 5, out=matrix)
        if not np.isfinite(matrix).all():
            raise FloatingPointError("非有限编码")
        return matrix

    out = {}
    if "control10" in need:
        out["control10"] = (scaled(continuous), np.column_stack(categorical), offsets)
    if any(name.startswith("focus") for name in need):
        # 用单字段的相加 logit 作为组合先验。编码中只保留组合相对先验的偏差。
        prior = np.empty(len(x), dtype=np.float32)
        for tr, va in splits:
            prior[va] = logit(y[tr].mean())
        for left, right in CONTEXT:
            left_codes = raw_codes[left]
            r = coarse_ids[right]
            cell = codefit(left_codes.astype(np.int64) * (int(r.max()) + 1) + r, fit)
            main = odds(marginal[left]) + odds(marginal[right]) - prior
            adjusted = odds(smooth(cell, expit(main), strength=240))
            extra.append(np.clip(adjusted - main, -1.0, 1.0))
        for ids in embeddings:
            category(ids)
        cols = [a for j, a in enumerate(continuous) if j not in suppress] + extra
        out["focus"] = (scaled(cols), np.column_stack(categorical), offsets)
    return out


class ValueNet(nn.Module):
    def __init__(self, features, slots, vocab):
        super().__init__()
        self.embedding = nn.Embedding(vocab, 6)
        nn.init.normal_(self.embedding.weight, std=0.25)
        self.linear = nn.Linear(features, 1)
        self.deep = nn.Sequential(
            nn.Linear(features + slots * 6, 384),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(384, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, a, b):
        return (
            self.linear(a) + self.deep(torch.cat([a, self.embedding(b).flatten(1)], 1))
        ).flatten()


# %% 三种子训练与缓存恢复
def train_one(matrix, y, fit, val, k):
    a, b, n = matrix
    a = torch.as_tensor(a, device=DEVICE)
    b = torch.as_tensor(b, device=DEVICE, dtype=torch.long)
    tr = torch.as_tensor(fit, device=DEVICE)
    use = torch.as_tensor(np.r_[val, np.arange(len(y), len(a))], device=DEVICE)
    label = torch.as_tensor(y[fit], device=DEVICE, dtype=torch.float32)
    mean = np.zeros(len(use))
    batch = min(2048, len(fit))
    for r in range(REPLICAS):
        model = init(8041 + 101 * r + k, lambda: ValueNet(a.shape[1], b.shape[1], n))
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
        steps = len(fit) // batch
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=0.003,
            epochs=VALUE_EPOCHS,
            steps_per_epoch=steps,
            pct_start=0.18,
        )
        for epoch in range(VALUE_EPOCHS):
            model.train()
            for ids in torch.randperm(len(fit), device=DEVICE)[: steps * batch].split(
                batch
            ):
                ix = tr[ids]
                opt.zero_grad(set_to_none=True)
                logits = model(a[ix], b[ix])
                loss = F.binary_cross_entropy_with_logits(logits, label[ids])
                loss.backward()
                opt.step()
                sched.step()
        model.eval()
        with torch.no_grad():
            mean += (
                torch.cat([model(a[i], b[i]) for i in use.split(8192)]).cpu().numpy()
                / REPLICAS
            )
    return mean[: len(val)], mean[len(val) :]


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
            v = numeric(x[name], fit)
            if name == "monthly_income":
                i = np.rint(v).astype(np.int64)
                add(i // 10000)
                add((i // 100) % 100)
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


def sequence_orders(groups, columns):
    rng = np.random.default_rng(479)
    ids = np.arange(len(groups))
    natural = [p for group in groups for p in group]
    priority = [
        "engagement_score",
        "burnout_score",
        "manager_support_score",
        "work_life_balance_score",
        "overtime_hours_per_week",
        "performance_rating",
    ]
    lead = [columns.index(c) for c in priority if c in columns]
    seq = lead + [i for i in ids if i not in lead]

    def flatten(order):
        return [j for i in order for j in groups[i]]

    tails = [j for g in groups for j in g[1:]]
    heads = [g[0] for g in groups]
    choices = [
        natural,
        flatten(ids[::-1]),
        tails + heads,
        heads + tails,
        flatten(seq),
        flatten(rng.permutation(ids)),
    ]
    for row in choices:
        assert sorted(row) == natural
    return torch.tensor(choices[:SEQ_ORDERS], dtype=torch.long, device=DEVICE)


class RecurrentDensity(nn.Module):
    # 第 j 个位置只能接触标签、当前字段名，以及 j 前面的取值。
    def __init__(self, n):
        super().__init__()
        self.field = nn.Embedding(n, D)
        self.value = nn.Embedding(2 + n * 256, D)
        self.cond = nn.Embedding(2, D)
        for block in [self.field, self.value, self.cond]:
            nn.init.normal_(block.weight, std=0.08)
        self.inorm = nn.LayerNorm(D)
        self.gru = nn.GRU(D, D, num_layers=2, batch_first=True)
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D * 3, bias=False))
        self.proj = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.SiLU(), nn.Linear(2 * D, D)
        )
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256))

    def forward(self, rows, order, label):
        target = rows.gather(1, order)
        prev = torch.cat([label[:, None], 2 + order[:, :-1] * 256 + target[:, :-1]], 1)
        h = self.field(order) + self.value(prev)
        rec, _ = self.gru(self.inorm(h))
        h = rec + h + self.cond(label)[:, None, :]
        b, length, d = h.shape
        q, k, v = (
            self.qkv(h)
            .reshape(b, length, 3, d // 32, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.proj(att.transpose(1, 2).reshape(b, length, d))
        logits = self.head(h + self.ff(h))
        return F.cross_entropy(
            logits.flatten(0, 1), target.flatten(), reduction="none"
        ).reshape(b, length)


def autocast():
    return torch.autocast("cuda", enabled=DEVICE == "cuda", dtype=torch.float16)


@torch.no_grad()
def sequence_predict(model, data, perms, prior):
    model.eval()
    outputs = []
    for batch in data.split(SEQ_BATCH // 2):
        both = batch.repeat(2, 1)
        hypothesis = torch.arange(2, device=DEVICE).repeat_interleave(len(batch))
        logits = []
        for perm in perms:
            with autocast():
                loss = model(both, perm.expand(len(both), -1), hypothesis)
            no, yes = loss.float().sum(1).chunk(2)
            logits.append(no - yes)
        outputs.append((torch.stack(logits).mean(0) + prior).cpu())
    return torch.cat(outputs).numpy()


def sequence_job(x, y, fit, val, k):
    a, groups = tokens(x, fit)
    data = torch.as_tensor(a, device=DEVICE, dtype=torch.long)
    rows = data[torch.as_tensor(fit, device=DEVICE)]
    labels = torch.as_tensor(y[fit], device=DEVICE, dtype=torch.long)
    perms = sequence_orders(groups, list(x.columns))
    model = init(19341 + k, lambda: RecurrentDensity(data.size(1)))
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.025, fused=DEVICE == "cuda"
    )
    steps = (len(fit) + SEQ_BATCH - 1) // SEQ_BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.001,
        epochs=SEQ_EPOCHS,
        steps_per_epoch=steps,
        pct_start=0.12,
        div_factor=10,
        final_div_factor=100,
    )
    scale = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    for e in range(SEQ_EPOCHS):
        model.train()
        total = torch.zeros((), device=DEVICE)
        for idx in torch.randperm(len(fit), device=DEVICE).split(SEQ_BATCH):
            order = perms[torch.randint(len(perms), (len(idx),), device=DEVICE)]
            opt.zero_grad(set_to_none=True)
            with autocast():
                loss = model(rows[idx], order, labels[idx]).mean()
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale.step(opt)
            scale.update()
            sched.step()
            total += loss.detach()
        avg = total.item() / steps
        if not np.isfinite(avg):
            raise FloatingPointError("生成模型损失异常")
        print(f"sequence fold {k} epoch {e + 1}/{SEQ_EPOCHS} NLL {avg:.5f}", flush=True)
    prior = logit(y[fit].mean())
    return (
        sequence_predict(
            model, data[torch.as_tensor(val, device=DEVICE)], perms, prior
        ),
        sequence_predict(model, data[len(y) :], perms, prior),
        [],
    )
