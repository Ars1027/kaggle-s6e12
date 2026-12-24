# Predicting Employee Attrition

[Kaggle Playground S6E12](https://www.kaggle.com/competitions/playground-series-s6e12) · [数据](https://www.kaggle.com/competitions/playground-series-s6e12/data) · [排行榜](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) · [全部任务](https://github.com/Ars1027/kaggle-s6e12/issues)

为每位员工预测离职概率。评分采用 ROC AUC，越高越好。团队每天最多提交 5 次，最终可选 2 份。截止时间为北京时间 **2027 年 1 月 1 日 07:59**。

## 开发分工

| 负责人 | 第一阶段 · 12 月 25–26 日 | 第二阶段 · 12 月 27–30 日 |
| --- | --- | --- |
| Ars1027 | [#1 数据、分折与预测接口](https://github.com/Ars1027/kaggle-s6e12/issues/1) | [#6 融合选权与提交文件](https://github.com/Ars1027/kaggle-s6e12/issues/6) |
| 784106968 | [#2 逻辑回归初始化 LightGBM](https://github.com/Ars1027/kaggle-s6e12/issues/2) | [#4 分层目标编码](https://github.com/Ars1027/kaggle-s6e12/issues/4) |
| Z-TianX | [#3 XGBoost 与频次、数位特征](https://github.com/Ars1027/kaggle-s6e12/issues/3) | [#5 表格神经网络](https://github.com/Ars1027/kaggle-s6e12/issues/5) |

## 模型如何合并

1. 将官方三份 CSV 放入 `data/`。按原始行序对 `attrition` 分层五折，固定 `shuffle=True, random_state=42`。每行用没训练过它的模型预测一次，组成折外预测（OOF）。
2. 每个模型在 `artifacts/<name>/` 下输出 `oof.csv`（`id,fold,pred`）和 `test.csv`（`id,pred`）。按 `id` 合并，先平均两路浅树的预测，再比较分层编码和神经网络带来的增益。
3. 稳健版保留跨折表现稳定的简单组合，冲刺版使用加权融合。两份文件均按官方样例行序输出 `id,attrition` 到 `submissions/`。
