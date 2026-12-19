# 医疗保险欺诈识别与风险防范

*Medicare Fraud Detection: supervised models, SHAP explanation, and risk-control strategy generation.*

## 背景

美国每年有大量医保欺诈和骗保行为，而且常常不是单人作案：医生和病人一起造假账、病人之间组团骗保、一个医生编码背后挂着一串机构。这类行为在传统的规则式风控里很难抓——规则写得再细，骗保的人换一种手法就绕过去了。

这个仓库是研究生期间做的一段小研究：拿 CMS Medicare Part B 公开数据和 OIG LEIE 排除名单，测试 AutoResearch 式的自动化实验和多层机器学习，能不能把这类欺诈行为识别出来。识别只是第一步——再往下走一层，用模型解释和规则生成，把「高风险分数」变成风控能用的复核策略。

## 数据范围

两份美国联邦政府的公开数据，按医生的 NPI（National Provider Identifier，美国医生唯一编码）连接：

| 数据源 | 是什么 | 在项目里的角色 |
| --- | --- | --- |
| CMS Medicare Part B | 美国医保服务中心（CMS）发布的医师服务汇总公开数据：每个医生（NPI）× 每种服务代码（HCPCS）的服务量、收费、医保支付金额 | 生成行为特征 |
| OIG LEIE | 美国卫生与公众服务部监察长办公室（OIG）维护的排除名单，每月更新，收录因欺诈等行为被禁止参与联邦医保的个人和实体 | 提供正例标签 |

官方入口：

- CMS Medicare Physician & Other Practitioners 数据集（原 Physician and Other Supplier PUF）：https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners
- OIG LEIE 排除名单数据库：https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/

样本按医生 × HCPCS 服务代码一行组织，共 11 个特征：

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

数据切分 train / val / test 三份 `.npz`，随机种子 42。原始数据不随仓库发布（都是公开数据源，可自行下载），复现时按 `base_config.py` 里的路径放好这三个文件。

## 目标变量 Y

- **y = 1**：这个医生出现在 LEIE 排除名单里；
- **y = 0**：正常行医。

两件事要先说清楚：

- **正例很少**。被排除的医生占比很小，是典型的类不平衡。处理：LR 和 RF 用 `class_weight='balanced'`，XGBoost 用 `scale_pos_weight=10`；评估主指标不用 accuracy 和 ROC-AUC（不平衡下会虚高）。
- **这是代理标签**。LEIE 只收录已经查实并处理的案子，模型学到的是「行为模式和已证实欺诈的相似度」，不是完整欺诈率。读结果时要带着这个边界。

## 做法

```mermaid
flowchart LR
    A[数据融合<br/>CMS Part B × LEIE] --> B[统计检验<br/>相关性 / 组间差异 / 离群点]
    B --> C[四个模型横向对比<br/>LR / RF / XGBoost / DNN]
    C --> D[评估<br/>PR-AUC / F2 / Lift@10%]
    C --> E[SHAP 解释]
    D --> F[策略生成<br/>规则 + 阈值手册]
    E --> F
```

**1. 先做统计检验，再谈建模**

- Spearman 相关 + FDR 多重检验校正，看特征之间、特征和标签的关系；
- 欺诈组 vs 正常组做 Mann-Whitney U 检验并报效应量——分清「统计显著」和「实际有用」；
- IQR 离群点分析（hexbin 密度 + Q-Q 图），并统计离群点里的欺诈浓度。欺诈场景下异常值经常是信号，不是脏数据。

**2. 四个模型，同一套特征，横向对比**

| 模型 | 关键设置 |
| --- | --- |
| Logistic Regression | L2 正则，C=1.0，class_weight=balanced |
| Random Forest | 300 棵树，max_depth=10，class_weight=balanced |
| XGBoost | 200 轮，depth=8，lr=0.1，subsample/colsample=0.8，scale_pos_weight=10 |
| DNN | 128-64-32，dropout 0.3，batch 512，早停 patience=10 |

所有模型固定 `RANDOM_SEED=42`，基类统一封装训练、评估和过拟合检查（学习曲线 + 特征扰动）。

**3. 评估按风控的口径来**

- **PR-AUC**：不平衡下的整体排序质量；
- **F2-Score**：查全优先——漏掉一个真骗子比多查一个正常人的代价高。在 0.1–0.9 阈值网格上取最优；
- **Lift@10%**：按分数排序的前 10% 医生里，欺诈浓度是随机抽样的几倍。复核人力有限时，这个数字直接对应投放策略；
- **KS 值**：正负样本分数分布的最大间距，看区分度。

**4. 解释（SHAP）**

每个模型输出特征重要性 summary、单特征 dependence 图和交互 violin 图——回答「哪些行为模式把风险推了上去」。

**5. 策略生成（`strategy_generator.py`）**

- 浅层决策树（深度 ≤3）导出可以直接读的判定规则；
- 输出 0.1 / 0.3 / 0.5 / 0.7 / 0.9 五档阈值下的精确率和查全率；
- 合成 `fraud_prevention_manual.txt`：Top-5 风险特征 + 阈值表 + 规则，交给风控当复核指引。

## 结果

模型对比（测试集）：

| 模型 | PR-AUC | F2-Score | Lift@10% | KS |
| --- | --- | --- | --- | --- |
| **XGBoost** | **0.892** | **85.34%** | **3.45x** | **0.39** |
| Random Forest | 0.878 | 83.21% | 3.21x | 0.36 |
| DNN | 0.865 | 82.15% | 3.12x | 0.34 |
| Logistic Regression | 0.843 | 80.56% | 2.98x | 0.32 |

怎么读这张表：

- **Lift@10% = 3.45x（XGBoost）**：把所有医生按风险分数从高到低排，前 10% 里被排除医生的浓度是随机抽样的 3.45 倍。复核人力有限，这就是投放依据。
- **树模型比线性模型好，但没拉开差距**：XGBoost 对 LR 的 PR-AUC 也就高 5 个点左右。行为特征里的强信号基本是单调的（服务量、费用强度），线性模型能抓到大头——如果业务更看重解释性，LR 不是不能用。
- **混淆矩阵和阈值是一笔账**：

| | 预测 = 高风险 | 预测 = 正常 |
| --- | --- | --- |
| **实际 = 排除** | TP → 进入复核 | FN → 漏判，直接损失 |
| **实际 = 正常** | FP → 误报，复核成本 | TN |

  阈值上移，误报降、漏判升；下移反过来。模型不替业务定阈值——代码输出五档下的精确率 / 查全率，选哪一档由风控按复核人力和漏判代价算。

每份模型的评估报告（PR-AUC / F2 最优阈值 / Lift）落在 `output/evaluation/`，SHAP 图落在 `output/figures/`。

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

两条注意：

- 按 `base_config.py` 的路径准备 `train/val/test.npz`；代码当年按 `config/ utils/ models/` 的包结构组织，仓库现在是平铺的，直接跑需要先按这个结构归置文件；
- 输出：`output/logs` 实验日志、`output/models` 模型文件、`output/evaluation` 评估报告与策略手册、`output/figures` 300dpi 图。

## 局限和下一步

- 特征只有服务量 / 费用类的汇总行为数据，没有临床明细；
- 标签是 LEIE 代理标签，只覆盖已查实的案子；
- 没做时序特征，也没做图谱——同一个 NPI 关联多家机构、医患共同异常这类团伙信号还没进模型。背景里说的图谱方向，是下一步最值得做的。

---

> Kept as learning history; not presented as a current production project.
