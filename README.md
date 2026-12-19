<div align="center">

# 医保欺诈识别与风险防控

**从异常识别，走到可解释的风控策略。**

*Healthcare Fraud Risk: from anomaly detection to explainable risk strategy.*

</div>

这是一个基于公开医保数据的欺诈风险实验：把 **CMS Medicare Part B** 汇总数据与 **OIG LEIE 排除名单**连接起来，完成从异常识别到模型解释、再到风控策略输出的完整链路。

## 背景：分数不能直接变成动作

单纯得到一个高风险分数并不能直接支持业务动作。风控人员还需要知道：

- 哪些行为模式推动了风险；
- 模型判断能否被解释；
- 高风险样本应该进入什么复核或规则；
- 阈值变化会怎样影响漏判与误判。

本项目围绕这四个问题组织：每个模型输出之后，都跟着解释层（SHAP）和策略层（规则 + 阈值手册），而不是停在分数本身。

## 数据范围

| 数据源 | 内容 | 用途 |
| --- | --- | --- |
| CMS Medicare Part B（医师/供应商汇总公开数据） | 按 NPI × HCPCS 聚合的服务量与支付字段 | 行为特征来源 |
| OIG LEIE（List of Excluded Individuals/Entities） | 被禁止参与联邦医保项目的个人/实体名单 | 正例标签来源 |

**分析单元**：医生（NPI）× HCPCS 服务代码粒度的一行，两份数据按 NPI 关联。

**特征（11 个）**：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| Tot_Benes | 数值 | 总受益人数 |
| Tot_Srvcs | 数值 | 总服务次数 |
| Tot_Bene_Day_Srvcs | 数值 | 按天计的服务量 |
| Avg_Sbmttd_Chrg | 数值 | 平均提交费用 |
| Avg_Mdcr_Alowd_Amt | 数值 | 医保允许支付金额 |
| Avg_Mdcr_Pymt_Amt | 数值 | 医保实际支付金额 |
| Bil_Wk_Avg_SC | 数值 | 周均服务次数（计费强度） |
| Rndrng_Prvdr_Type | 类别 | 医生执业类型 |
| Rndrng_Prvdr_Gndr | 类别 | 性别 |
| HCPCS_Cd | 类别 | 医保服务代码 |
| Place_Of_Srv | 类别 | 服务地点 |

数据按 `train / val / test` 三份 `.npz` 划分，随机种子固定为 42。原始数据未随仓库发布（均为公开数据源，可自行下载）。

## 目标变量 Y

- **y = 1**：该医生出现在 OIG LEIE 排除名单中；
- **y = 0**：正常行医。

两个需要交代的性质：

1. **正例稀少**：被排除医生只占极小比例，是典型的类不平衡问题。处理方式：LR / RF 用 `class_weight='balanced'`，XGBoost 用 `scale_pos_weight=10`。
2. **标签是代理标签**：LEIE 只覆盖已被查实并排除的案例，模型学到的是「异常行为模式与已证实欺诈的相似度」。因此评估以 PR-AUC 和 Lift 为主，而不看 ROC-AUC 与 accuracy。

## 方法

```mermaid
flowchart LR
    A[数据融合<br/>CMS Part B × LEIE] --> B[数据探索<br/>相关性 / 组间差异 / 离群点]
    B --> C[建模<br/>LR / RF / XGBoost / DNN]
    C --> D[评估<br/>PR-AUC / F2 / Lift@10%]
    C --> E[SHAP 解释<br/>summary / dependence]
    D --> F[策略生成<br/>规则 + 阈值手册]
    E --> F
```

**1. 数据探索（统计检验，不只是看图）**

- Spearman 相关 + FDR 多重检验校正；
- 欺诈组 vs 正常组的 Mann-Whitney U 检验 + 效应量；
- IQR 离群点分析（hexbin 密度 + Q-Q 图），并统计离群点中的欺诈浓度。

**2. 建模（同一套特征横向对比）**

| 模型 | 关键设置 |
| --- | --- |
| Logistic Regression | L2 正则，C=1.0，class_weight=balanced |
| Random Forest | 300 棵树，max_depth=10，class_weight=balanced |
| XGBoost | 200 轮，depth=8，lr=0.1，subsample/colsample=0.8，scale_pos_weight=10 |
| DNN | 128-64-32，dropout 0.3，batch 512，早停 patience=10 |

所有模型固定 `RANDOM_SEED=42`，基类统一封装训练、评估与过拟合检查（学习曲线 + 特征扰动）。

**3. 评估（按风控业务口径选指标）**

- **PR-AUC**：不平衡下的整体排序质量；
- **F2-Score**：查全优先（漏判代价 > 误报代价），在 0.1–0.9 阈值网格上取最优；
- **Lift@10%**：分数前 10% 样本中的欺诈浓度相对随机抽样的倍数，直接对应「复核资源集中投放的收益」。

**4. 解释（SHAP）**：对每个模型输出特征重要性 summary、单特征 dependence 图和交互 violin 图，回答「哪些行为模式推动了风险」。

**5. 策略生成（`strategy_generator.py`）**

- 浅层决策树（max_depth≤3）导出可直接读的判定规则；
- 输出 0.1 / 0.3 / 0.5 / 0.7 / 0.9 五档阈值下的精确率与查全率；
- 合成 `fraud_prevention_manual.txt`：Top-5 SHAP 特征 + 阈值表 + 规则，即交给风控的复核指引。

## 结果

模型对比（测试集）：

| 模型 | PR-AUC | F2-Score | Lift@10% | KS |
| --- | --- | --- | --- | --- |
| **XGBoost** | **0.892** | **85.34%** | **3.45x** | **0.39** |
| Random Forest | 0.878 | 83.21% | 3.21x | 0.36 |
| DNN | 0.865 | 82.15% | 3.12x | 0.34 |
| Logistic Regression | 0.843 | 80.56% | 2.98x | 0.32 |

怎么读这些数字：

- **Lift@10% = 3.45x（XGBoost）**：按风险分数排序的前 10% 医生中，被排除医生的浓度是随机抽样的 3.45 倍。复核人力有限，这是把模型分数变成投放策略的直接依据。
- **树模型 > 线性模型，但差距不大**：XGBoost 对 LR 的 PR-AUC 提升约 5 个点。行为特征里的强信号基本是单调的（服务量 / 费用强度），线性模型也能抓到大头。
- **混淆矩阵与阈值的取舍**：

| | 预测 = 高风险 | 预测 = 正常 |
| --- | --- | --- |
| **实际 = 排除** | TP → 进入复核 | FN → 漏判（直接损失） |
| **实际 = 正常** | FP → 误报（复核成本） | TN |

  阈值上移：FP↓、FN↑；阈值下移：FN↓、FP↑。模型不替业务定阈值——代码输出五档阈值下的精确率 / 查全率，由风控按复核人力与漏判代价选定。
- 各模型的完整评估报告（PR-AUC / F2 最优阈值 / Lift）输出在 `output/evaluation/`，SHAP 图输出在 `output/figures/`。

## 仓库结构

```text
run_experiment.py      一键实验：数据 → 4 模型 → 评估 → SHAP → 策略
base_config.py         特征清单 / 随机种子 / 输出路径
model_config.py        各模型超参
data_analysis.py       统计检验：Spearman+FDR / Mann-Whitney U / 离群点
data_analyzer.py       实验数据分析报告（分布 / 相关性 / 类不平衡）
base_model.py          模型基类：训练 / 评估 / 过拟合检查
logistic.py / random_forest.py / xgboost_model.py / dnn.py
model_explainer.py     SHAP 解释（summary / dependence / violin）
strategy_generator.py  规则生成 + 阈值手册
evaluation.py          LaTeX 模型对比表
checksum.py            输出文件 MD5 一致性校验
```

## 运行

```bash
pip install numpy pandas scikit-learn xgboost shap matplotlib seaborn joblib
python run_experiment.py
```

- 运行前按 `base_config.py` 中的路径准备 `train/val/test.npz`；代码按当年的 `config/ utils/ models/` 包结构组织，在平铺目录下直接运行需按该结构归置文件。
- 输出：`output/logs`（实验日志）、`output/models`（模型文件）、`output/evaluation`（评估报告与策略手册）、`output/figures`（300dpi 图）。

## 局限

- 特征是服务量 / 费用类的汇总行为特征，不含临床明细；标签为 LEIE 代理标签；
- 未包含时序特征与网络关联特征（同一 NPI 关联多机构等）——这两类是后续值得做的方向。

---

> Kept as learning history; not presented as a current production project.
