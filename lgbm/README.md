# LGBM 工作流（负责人 784106968）

对应任务：

- Issue #2：独立训练浅层 LightGBM（原始特征路径）。
- Issue #4：增强版 LightGBM，加入三层分层目标编码与 L2 逻辑回归初始 logit。

只修改 `lgbm/`，不依赖其他成员的代码或预测文件。

## 输入

脚本只读取竞赛官方三份 CSV：

- `train.csv`：包含 `id`、特征列和 `attrition`（`Yes=1`、`No=0`）。
- `test.csv`：包含 `id` 与特征列。
- `sample_submission.csv`：用于对齐测试集输出顺序。

数据目录自动按以下顺序查找，无需指定环境相关硬编码路径：

1. `--data-dir` 指定目录；
2. 仓库根目录的 `data/`；
3. 当前工作目录的 `data/`；
4. `/kaggle/input/competitions/playground-series-s6e12/`；
5. `/kaggle/input/playground-series-s6e12/`；
6. 递归扫描 `/kaggle/input/` 下同时包含三份 CSV 的目录。

`id`、`attrition`、`fold` 不会作为特征。训练行保持原始顺序，使用
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`，折号 0–4。

## 依赖

Python 3.10+，仅 CPU，无需 GPU、联网或额外数据。依赖见 `lgbm/requirements.txt`：

```bash
python -m pip install -r lgbm/requirements.txt
```

## 运行方式

在仓库根目录执行：

```bash
# 默认：先选择基础 LightGBM 超参数，再运行增强版，按整体折外 AUC 自动保留更高者
python lgbm/train.py

# 只运行 Issue #2 的原始特征浅层 LightGBM
python lgbm/train.py --mode baseline

# 只运行 Issue #4 的增强版（使用默认浅层配置）
python lgbm/train.py --mode enhanced

# 指定数据或输出目录
python lgbm/train.py --data-dir data --output-dir artifacts/lgbm
```

Kaggle Notebook 服务器上，将本仓库上传到工作目录并挂载 `playground-series-s6e12`
数据集后，在仓库根目录（Notebook 中为带 `lgbm/train.py` 的目录）执行同样的命令，例如：

```bash
python -m pip install -r lgbm/requirements.txt
python lgbm/train.py
```

也可以先把仓库克隆到工作目录：

```bash
git clone https://github.com/Ars1027/kaggle-s6e12.git
cd kaggle-s6e12
python -m pip install -r lgbm/requirements.txt
python lgbm/train.py
```

其他可选参数：`--max-rounds`（默认 4000）、`--early-stopping-rounds`（默认 200）。

## 输出

运行完成后只写入两份配套预测文件，列名与行序严格遵循组内约定：

- `artifacts/lgbm/oof.csv`：`id,fold,pred`，每条训练记录一条折外概率。
- `artifacts/lgbm/test.csv`：`id,attrition`，按 `sample_submission.csv` 样例行序写入五折平均概率。

终端会打印各候选配置/折的 AUC、最佳迭代轮数、基础版与增强版的整体折外 AUC，
以及最终选中的版本。`--mode auto` 只在增强版严格高于基础版时交付增强版。

## 方法说明

### 基础浅层 LightGBM（Issue #2）

- 数值列保留原始大小关系；类别列只在当前训练折建立词表，使用 LightGBM 原生
  `categorical_feature`，未知类别编码为 `-1`（LightGBM 视为缺失）。
- 二分类目标、AUC 早停、`learning_rate=0.03`、初始 6 个叶子。
- 按五折整体折外 AUC 依次选择 `num_leaves`（4/6/16）、`min_child_samples`
  （50/100/300）与 `lambda_l2`（0/1/10）。
- 每折独立训练，使用早停得到的最佳轮次生成该折验证集与测试集预测。

### 增强版（Issue #4）

- 对 `engagement_score`、`burnout_score`、`manager_support_score`、
  `work_life_balance_score`、`overtime_hours_per_week`、`salary_hike_pct`、
  `years_since_promotion`、`performance_rating`（取数据中存在的数值列）建立
  **全局 → 粗分箱 → 精确值** 三层目标统计，平滑公式为
  `(正例数 + α × 上层概率) / (样本数 + α)`；未见精确值退回粗分箱，未见分箱或缺失退回全局。
  分箱为训练子集上的分位数边界（默认 16 箱，`alpha_bin=50`、`alpha_value=20`）。
- 外层训练行使用内层 5 折交叉拟合得到的目标统计与逻辑回归 logit；外层验证集和
  测试集只使用外层训练折拟合的映射。分箱边界、词表和目标统计均只在对应训练子集拟合。
- 用所有数值列的分位数分箱（16 箱）和所有类别列的稀疏独热编码训练 L2 逻辑回归
  （`solver=lbfgs`、`C=1.0`），输出作为 LightGBM 的初始 logit。
- LightGBM 的输入为“原始特征 + 分层目标编码特征”，训练拟合时传入内折初始
  logit，验证集传入对应初始 logit；推理时 `sigmoid(树原始分数 + 逻辑回归 logit)`。
- 固定使用基础版选出的浅层超参数，与基础版比较整体折外 AUC，最终只交付得分更高者。
