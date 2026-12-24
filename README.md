# Predicting Employee Attrition

[Kaggle S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) · [官方数据](https://www.kaggle.com/competitions/playground-series-s6e12/data) · [任务列表](https://github.com/Ars1027/kaggle-s6e12/issues)

三人分别训练自己的模型。每人只需要官方 CSV 和自己的目录，每人交付一组中间预测，团队最终只提交一份文件。每个人的两项任务可以在同一分支完成。

| 负责人 | 只修改这个目录 | 独立模型 · 12 月 26 日前 | 本人增强 · 12 月 28 日前 |
| --- | --- | --- | --- |
| Ars1027 | `mlp/` | [#1 表格神经网络](https://github.com/Ars1027/kaggle-s6e12/issues/1) | [#6 分段线性编码与多种子平均](https://github.com/Ars1027/kaggle-s6e12/issues/6) |
| 784106968 | `lgbm/` | [#2 浅层 LightGBM](https://github.com/Ars1027/kaggle-s6e12/issues/2) | [#4 分层目标编码与逻辑回归初值](https://github.com/Ars1027/kaggle-s6e12/issues/4) |
| Z-TianX | `xgb/` | [#3 浅层 XGBoost](https://github.com/Ars1027/kaggle-s6e12/issues/3) | [#5 频次、数位与交互特征](https://github.com/Ars1027/kaggle-s6e12/issues/5) |

## 每个人的交付约定

- 在仓库根目录的 `data/` 放入 `train.csv`、`test.csv` 和 `sample_submission.csv`。各自维护目录内的 `requirements.txt`、`train.py` 和预处理逻辑，独立安装依赖。运行入口为 `python <目录>/train.py`。
- 保持原始训练行序，`attrition` 按 Yes=1、No=0 映射。各自在本地执行 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，折号从 0 开始。模型的随机种子可自行选择。
- 每人把选定版本的两份预测放入 `artifacts/<目录>/`。同一版本的两份文件一起更新，其他实验放在别处。

| 文件 | 列名 | 内容 |
| --- | --- | --- |
| `test.csv` | `id,attrition` | 按官方样例行序写入五折平均离职概率 |
| `oof.csv` | `id,fold,pred` | 训练集每行一条折外预测，该行所在折未参与模型拟合 |

## 最后只提交一份

代码按任意顺序合并。预测文件已被 Git 忽略，组内单独汇总三个 `artifacts/` 子目录，或在合并后运行各自的训练入口重新生成。汇总者只需要官方数据、已有预测和以下命令。

```bash
python -m pip install numpy pandas scikit-learn
python blend.py
```

脚本按 `id` 对齐预测，核对折号，在同一批折外样本上比较各单模型、等权平均与步长 0.1 的非负加权组合。以整体 ROC AUC 最高者生成唯一提交文件 **`submissions/final.csv`**，精确同分优先单模型。终端显示各模型得分、选中分数与权重。脚本不会上传到 Kaggle。

模型缺席时无需改代码，脚本只读取存在 `test.csv` 的目录。仅一路时直接使用该路，多路时各自都要有配套的 `oof.csv`。正式提交前核对终端列出的参与模型和权重。
