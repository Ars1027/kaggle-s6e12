# Predicting Employee Attrition

[Kaggle S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) · [官方数据](https://www.kaggle.com/competitions/playground-series-s6e12/data) · [最终运行记录](solution/final.ipynb)

团队选定 **V8 的 `V7_add`**。Kaggle 公开榜 ROC AUC 为 **0.83876**，五折折外预测（OOF）ROC AUC 为 **0.83746177**。公开榜分数来自团队提交，最终排名以 Kaggle 私榜为准。

| 版本 | 融合输入 | OOF ROC AUC |
| --- | --- | ---: |
| V6 | 三人预测、补充树模型、字段模型、ValueNet 和序列模型，共 11 列 | 0.83737795 |
| V7 | 在 V6 上加入 3 列五折和十折 ValueNet 预测 | 0.83740860 |
| V8 · V7_add | 保留 V7 的 14 列，追加双种子十折字段模型的 2 列 | **0.83746177** |

两个种子 907 和 6907 分别输出固定顺序和混合顺序的概率。按顺序类型在种子间取均值，再转成 logit。最终 16 列在每个训练折内标准化，用带 L2 正则的逻辑回归融合。V8 比 V7 的 OOF 高 0.00005317，原五个验证折均有提升。

## 团队分工

| 负责人 | 目录 | 独立模型 | 增强实验 |
| --- | --- | --- | --- |
| Ars1027 | `mlp/` | [#1 表格神经网络](https://github.com/Ars1027/kaggle-s6e12/issues/1) | [#6 分段线性编码与多种子平均](https://github.com/Ars1027/kaggle-s6e12/issues/6) |
| 784106968 | `lgbm/` | [#2 浅层 LightGBM](https://github.com/Ars1027/kaggle-s6e12/issues/2) | [#4 分层目标编码与逻辑回归初值](https://github.com/Ars1027/kaggle-s6e12/issues/4) |
| Z-TianX | `xgb/` | [#3 浅层 XGBoost](https://github.com/Ars1027/kaggle-s6e12/issues/3) | [#5 频次、数位与交互特征](https://github.com/Ars1027/kaggle-s6e12/issues/5) |

## 复现选定方案

[原始 Notebook](solution/final.ipynb) 保留了 Kaggle 续跑日志、候选比较和文件生成记录。原运行挂载了官方数据、团队的 `s6e12-v8-ready.zip` 和首个种子的 `s6e12-v8-seed907.zip`。私有缓存和最终 CSV 未上传。

没有这些缓存时，可用 [reproduce.py](solution/reproduce.py) 从三组团队预测重训后续模型。将官方 `train.csv`、`test.csv`、`sample_submission.csv` 放在仓库根目录的 `data/` 下，在支持 CUDA 的环境中从仓库根目录执行以下命令。

```bash
python -m pip install -r solution/requirements.txt
python mlp/train.py --round2
python -m solution.reproduce
```

- [LightGBM](https://github.com/Ars1027/kaggle-s6e12/pull/9) 和 [XGBoost](https://github.com/Ars1027/kaggle-s6e12/pull/8) 的两组预测已随 PR 合并到 `artifacts/lgbm/` 和 `artifacts/xgb/`。已有原始 MLP 预测时可跳过第二条命令，放入 `artifacts/round2/mlp/` 或 `artifacts/mlp/`，优先读取前者。
- 每组包含 `oof.csv`（id、fold、pred）和 `test.csv`（id、attrition）。入口按 id 对齐并检查五折编号。训练集保持官方行序，Yes 为 1，No 为 0。使用 `StratifiedKFold(5, shuffle=True, random_state=42)`，十折由每个原验证折再分为两半得到。
- 重训结果写入 `submissions/replay/final.csv`，不会上传到 Kaggle。V8 的双种子分折缓存保存在 `artifacts/replay/team-v8-cache/`。换数据或更改行序后应隔离旧缓存。训练耗时较长，硬件和依赖版本可能导致数值差异。
- 根目录的 `blend.py` 保留了早期三模型加权基线。最终运行使用上面列出的 16 列融合流程。

## 原始提交文件校验

团队归档的 CSV 包含 299,867 行，列名为 `id,attrition`。以下 SHA-256 仅用于核对原始文件。

```text
6d20de305d9fb6d1c92457a97996cf6d4235fcd27707308c85243cafbadd0d2d
```
