# 2025 MCM Problem C 赛题分析与建模报告

本赛题共 3 个子问题。

> **说明**：严格依据题面（[2025_MCM_Problem_C.pdf](file:///D:/Desktop/美赛/2025/2025_MCM_Problem_C.pdf) Page 2）的 3 个顶层核心问题进行拆解：
> - **子问题一**：国家奖牌榜预测与结构机制建模（含 **1A** 金牌/总奖牌预测与 2028 预测区间、**1B** 零奖牌国家首牌突破数量与赔率、**1C** SDE 项目结构与东道主选项目效应 3 个耦合子任务）；
> - **子问题二**：“名帅效应”（Great Coach Effect）实证识别、贡献量化与三国定向投资建议；
> - **子问题三**：基于模型的原创洞见提炼与国家奥委会（NOC）可执行战略启示。
> 上述 3 个子问题（5 大核心建模模块）通过统一的“国家–项目–年份”三维面板串联，形成从数据底座到因果决策的完整闭环。

---

## 0. 赛题分析与子问题拆解

### 0.1 比赛硬性红线
1. **严格数据边界**：所有预测模型与统计分析**必须且只能**使用官方提供的 5 个原始 CSV 文件（`data/raw/*.csv`）；外部资料（如郎平、Béla Károlyi 执教履历、2028 洛杉矶官方增减项目背景）**仅用于背景解释、案例真值核查与敏感性情景设计**，严禁作为模型训练集输入特征。
2. **数据清洗的建模地位**：题面明确指出 IOC 历史国名变更与记录异常的处理是建模本身的重要组成部分，所有清洗与映射规则必须可复现并接受敏感性检验。
3. **最终论文约束**：英文主论文 PDF 不超过 **25 页**（含 1 页 Summary Sheet、Table of Contents、正文、References；AI Use Report 附文末不计入 25 页）；中文版作为英文主论文的对应翻译版，共用 `figures/*.pdf` 英文图表。

### 0.2 各子问题输入、输出、指标、约束与依赖关系

#### 子问题一：奥运奖牌榜预测、零奖牌突破与项目结构效应
- **子任务 1A（奖牌榜预测与 2028 预测区间）**
  - **输入数据**：`summerOly_medal_counts.csv`、`summerOly_hosts.csv`、`summerOly_programs.csv`、`summerOly_athletes.csv`。
  - **预测对象**：各参赛国 $c$ 在第 $t$ 届（重点预测 $t=2028$）的金牌数 $G_{c,t}$、总奖牌数 $T_{c,t}$、95% 预测区间 $[L_{c,t}, U_{c,t}]$，以及相对 2024 年的进步/退步概率 $P(\text{Improve}_c)$、$P(\text{Decline}_c)$。
  - **评价指标**：Expanding-Window 时间滚动验证的 $\text{MAE}$、$\text{RMSE}$、$R^2$、Spearman 秩相关系数 $\rho$、95% 预测区间覆盖率 $\text{PICP}_{0.95}$ 与平均区间宽度 $\text{MPIW}$。
  - **约束条件**：$G_{c,t} \ge 0$，$T_{c,t} \ge G_{c,t}$；2028 全局守恒校准 $\sum_c \hat{G}_{c,2028} \approx N_{2028}^{\text{events}}$、$\sum_c \hat{T}_{c,2028} \approx \hat{\rho}_{T/G} N_{2028}^{\text{events}}$；严防时序数据泄露。
  - **依赖关系**：依赖预处理统一面板与子任务 1C 的东道主/设项暴露度特征；为子问题二提供去除了国家整体趋势的基线预测。
  - **规划图表**：`fig1_backtest_performance.pdf`（回测散点与误差对比图）、`fig2_2028_medal_projections.pdf`（2028 Top 15 奖牌预测与 95% 区间森林图）、`fig3_2024_vs_2028_movers.pdf`（升降幅 Top 国家哑铃图/棒棒糖图）及 2028 完整预测表。

- **子任务 1B（零奖牌国家首牌突破数量与赔率）**
  - **输入数据**：`summerOly_athletes.csv`（2024 活跃参赛且历史零奖牌的 66 个主权 NOC 及历届破零记录）、`summerOly_medal_counts.csv`。
  - **预测对象**：2028 年历史零奖牌国 $i \in \mathcal{Z}_{2028}$ 首次夺牌的概率 $p_i$、预期首次夺牌国家总数 $\mathbb{E}[K_{2028}]$、精确分布 $P(K_{2028}=k)$ 与赔率 $\text{Odds}(A)=P(A)/(1-P(A))$。
  - **评价指标**：Brier Score、Log-Loss、AUC-ROC（样本极度不平衡下优于 Accuracy）及校准曲线可靠性。
  - **约束条件**：$0 \le p_i \le 1$；严格剔除 `AIN`、`EOR`、`ROC`、`EUN`、`IOA`、`Mixed team` 等非主权实体后再统计首次夺牌数。
  - **依赖关系**：与 1A 互补，共同覆盖“已上榜国 + 历史零奖牌国”全体参赛代表团。
  - **规划图表**：`fig4_first_medal_distribution.pdf`（2028 破零国家数泊松-二项 PMF 与高潜力候选国概率/赔率图）。

- **子任务 1C（SDE 项目结构与东道主选项目效应）**
  - **输入数据**：`summerOly_programs.csv`、`summerOly_athletes.csv`（含 `Sport`、`Event`、`Medal`）、`summerOly_hosts.csv`。
  - **预测/分析对象**：大项/分项/小项（SDE）设项弹性 $\beta_1$、一般东道主效应 $\beta_4$、东道主增选项目专项红利 $\beta_3$、各国优势项目贡献度 $w_{c,s}$、显示性比较优势 $\text{RCA}_{c,s}$ 与集中度 $\text{HHI}_c$。
  - **评价指标**：双向固定效应对数回归 $R^2$、系数显著性（$p$ 值与簇稳健标准误）。
  - **约束条件**：保持 IOC 的 Sport–Discipline–Event 术语严谨对应；团体项目按 `(Year, NOC, Canonical_Sport, Event, Medal)` 去重。
  - **依赖关系**：为 1A 提供项目奖牌池暴露度特征 $M_{c,t}^{\text{exp}}$ 与三阶段东道主机制依据；为子问题二剥离东道主增项混淆因素。
  - **规划图表**：`fig5_sport_importance_rca.pdf`（核心国家优势项目 RCA 热力图）、`fig6_host_effect_decomposition.pdf`（东道主三阶段效应与新增项目贡献分解图）。

#### 子问题二：“名帅效应”实证识别、贡献量化与三国投资建议
- **输入数据**：去重后的“国家–标准大项–年份”面板 $M_{c,s,t}$、`summerOly_hosts.csv`、`summerOly_programs.csv`（无教练字段）；外部公开案例（郎平、Béla Károlyi 执教时期）仅作事后真值校验。
- **决策/估计对象**：潜在名帅结构断点集合 $\hat{\mathcal{E}}_{\text{coach}}$、单次名帅引入平均处理效应 $\hat{\delta}_{\text{coach}}$（95% CI）、选定的 3 个目标国家及其最优投资项目 $(c^*, s^*)$ 的预期奖牌增量 $\Delta \hat{M}_{c^*, s^*}$。
- **评价指标**：结构断点 $Z_{c,s,t_0}$ 统计量、合成控制拟合前均方根误差 $\text{RMSPE}_{\text{pre}}$、安慰剂检验 $p$ 值、DID 系数显著性与名帅投资机会评分 $\text{CIOS}_{c,s}$。
- **约束条件**：不得用教练外部数据库训练模型；必须剥离东道主效应与国家整体实力同期上升的混杂偏移；不能给已接近满额垄断的项目推荐名帅。
- **依赖关系**：依赖 1C 的标准大项口径与东道主剥离；结果直接支撑子问题三的资源配置战略。
- **规划图表**：`fig7_great_coach_validation.pdf`（郎平/卡罗利真实案例合成控制反事实对比图）、`fig8_coach_effect_and_recommendations.pdf`（安慰剂检验分布与三国名帅投资预期增量图）。

#### 子问题三：原创洞见与国家奥委会（NOC）战略启示
- **输入数据**：子问题一（HHI、东道主生命周期轨迹、破零国特征）与子问题二（名帅投资边际收益）的计算输出，以及 `summerOly_athletes.csv` 性别分布演进数据。
- **产出对象**：3 项定量支撑的原创战略洞见（项目集中度–抗风险矩阵、东道主遗产保留率 $\text{LRR}_c$、女性夺牌效率红利 $\text{FME}_c$）及分梯队 NOC 决策框架。
- **评价指标**：洞见的统计显著性与可解释性（相关系数/组间检验 $p$ 值）。
- **规划图表**：`fig9_strategic_insights_matrix.pdf`（HHI-抗风险四象限与性别夺牌效率演进双联图）；另在 `4drawio` 阶段绘制总体技术路线图与模型架构流程图。

---

## 假设敏感性预检

### 模糊表述及解释

1. **歧义一：2028 年奥运赛程设项表（`summerOly_programs.csv`）实际缺失**
   - **背景**：题面 Page 3 描述 `summerOly_programs.csv` 涵盖 `1896 to 2032`，`data_dictionary.csv` 描述为 `1896 – 2028`，但实测原始文件最右列仅为 `2024`（总小项 329 个）。
   - **解释 A**：完全忽略 2028 项目变动，在全流程中将 2024 年 329 个小项直接视作 2028 真实赛程，不做任何情景讨论。
   - **解释 B（采用）**：严格遵守“仅使用官方数据训练”红线，主预测模型以 `2024` 赛程（329 个小项）作为基准设项输入；同时在敏感性分析中，基于 IOC 已公开的 LA28 赛程调整背景设置“东道主新增项目情景”（补充解释背景而非作为训练输入），评估设项变化对美日等国奖牌榜的边际影响。

2. **歧义二：历史政权更迭与中立/特殊代表团口径（`AIN`, `ROC`, `EOR`, `EUN`, `URS`, `GDR/FRG`）**
   - **背景**：题面允许决策历史名称变更，且 2024 年俄罗斯/白俄罗斯运动员以 `AIN`（个人中立运动员）参赛，未出现在 `summerOly_medal_counts.csv` 中，仅记录在 `summerOly_athletes.csv`。
   - **解释 A**：将所有原始 `NOC` 字符串视为完全独立国家建模，且直接将 `AIN`/`EOR` 等统计为 2024“首次夺牌国家”。
   - **解释 B（采用）**：建立“历史承继 + 现代主权”映射规则：统计“首次夺牌国家”时严格排除 `AIN, EOR, ROC, EUN, IOA, MIX, ANZ, BOH, ZZX` 等非主权实体；主预测将俄罗斯历届（`RUS` 1996–2016 + `ROC` 2020）作为同一体育实体保留历史统计特征，2028 主表沿用 2024 参赛基准（不含受限实体），并在敏感性分析中单列“俄罗斯全额回归情景”。

3. **歧义三：历史时间跨度选择（1896–2024 全历史 vs 现代奥运窗口）**
   - **背景**：1896–1924 年间参赛国不足 30 个且含大量已停办项目，1906 年届间运动会仅在 `athletes.csv` 出现而不在 `medal_counts.csv` 中，1980/1984 存在大规模政治抵制。
   - **解释 A**：对 1896–2024 所有届次等权拟合。
   - **解释 B（采用）**：剔除 1906 届间会；模型特征工程利用完整现代传承记录，但在主预测器训练窗上采用 **1988–2024（近 10 届现代周期，冷战后参赛格局稳定）** 为基准窗口并叠加指数时间衰减权重与 1980/1984 抵制虚拟变量（若扩展窗口至 1948+），在敏感性分析中对比 `1960–2024`、`1984–2024` 与 `1992–2024` 三种窗口误差。

4. **歧义四：`summerOly_athletes.csv` 团体项目重复计牌与跨表对齐**
   - **背景**：官方运动员表按人记录，导致篮球、接力、双打等项目每枚奖牌对应多名队员。
   - **解释 A**：直接对运动员表中 `Medal != 'No medal'` 行数求和作为国家奖牌数。
   - **解释 B（采用）**：国家总榜预测目标严格以官方 `summerOly_medal_counts.csv` 为唯一真值；项目级面板对 `summerOly_athletes.csv` 按 `(Year, NOC, Canonical_Sport, Event, Medal)` 去重得到项目级奖牌数，并与 `medal_counts.csv` 逐届对齐校验差异（如并列铜牌或 `AIN` 差异）。

5. **歧义五：无显式教练数据下“名帅效应”的因果识别方式**
   - **背景**：官方 5 张表均无教练字段，直接统计项目奖牌增加会把“东道主红利”“国家体委整体经费增长”误判为名帅效应。
   - **解释 A**：仅用单一国家某项目相邻两届奖牌差值 $\Delta M > 0$ 定义名帅效应。
   - **解释 B（采用）**：采用“残差结构断点筛查 + 合成控制法（SCM）/ 多期双重差分（DID）”两步法，先扣除国家同期总体奖牌趋势、项目设项变化与东道主效应，再检验项目残差的持续性阶跃，并用郎平与 Béla Károlyi 的历史执教窗口做外部真值校验。

### 快速验算与递进性检查

在正式编码前，已基于 `data/raw/` 原始文件完成以下快速实测验算，验证上述解释的合理性与子问题间的递进性：

1. **空白字符与总牌守恒验算**：
   - `summerOly_medal_counts.csv` 原表有 210 个去重 `NOC` 字符串，清洗尾部 `\xa0`（49 个国名受影响）后准确收敛为 **164 个唯一代表团名称**。
   - 2024 年官方奖牌榜金牌和为 **328 枚**；在 `summerOly_athletes.csv` 中核查 `AIN` 获 **1 金 3 银 1 铜**（共计 5 牌，含男子蹦床金牌）；$328 + 1 = 329$，与 `summerOly_programs.csv` 2024 年 `Total events = 329` **严丝合缝守恒**。
2. **团体去重差异验算**：
   - 以 2024 年美国为例，`athletes.csv` 中非 `No medal` 记录高达 **321 条**，按 `(Event, Medal)` 去重后为 **118 枚**，与 `medal_counts.csv` 的 **126 枚**接近但存在同项多牌/并列细节差异，证明解释 B（总榜认 `medal_counts`、分项用去重 `athletes`）极其必要。
3. **零奖牌国基数验算**：
   - 2024 年 `athletes.csv` 中首次夺牌的 NOC 共有 6 个（`AIN, ALB, CPV, DMA, EOR, LCA`），剔除非主权 `AIN` 与 `EOR` 后恰为 **4 个主权国**（阿尔巴尼亚、佛得角、多米尼克、圣卢西亚），与题干第 1 页原文列举完全一致。
   - 2024 年活跃参赛的 206 个 NOC 中，截至 2024 年底仍有 **66 个**历史零奖牌国，与题干 “More than 60 countries have still yet to win an Olympic medal” 完全吻合。
4. **东道主生命周期与设项递进性验算**：
   - 统计 1988–2024 连续 10 届东道主发现：当届相比上一届平均金牌提升 **+8.50 枚**、总牌提升 **+14.60 枚**；而下一届离开主场后，平均金牌仅回落 **-4.22 枚**、总牌仅回落 **-6.11 枚**（约 50% 的东道主红利会沉淀为赛后遗产）。若只设单一当届 0-1 变量，会低估 2024 法国赛后留存与误判 2028 美国基线。
   - 2020 东京日本在当届增选项目（棒垒球、空手道）直接收获 **5 枚奖牌（3 金）**；2024 巴黎法国在新增项目霹雳舞（Breaking）获 **1 枚银牌**——证实子任务 1C 的“东道主选项目效应”具有独立于一般主场效应的实证增量。
5. **名帅信号可识别性验算**：
   - 检查去重后的室内女排奖牌：中国女排在郎平首期（1996 银牌）与二期（2016 金牌）均出现夺牌回升，美国女排在郎平执教周期（2008）拿到银牌（此前 1996/2000/2004 三届无牌）；罗马尼亚女子体操在卡罗利执教首届（1976）即拿 7 牌（3 金），美国女子体操在 1984 跃升至 8 牌（2 金）并在 2004–2016 持续高位。说明无教练标签下通过结构断点检测是可以捕捉到真实信号的。

### 最终采用的解释

| 歧义项 | 最终采用口径 | 备选/敏感性对照方案 |
| :--- | :--- | :--- |
| 2028 赛程缺失 | 以 `2024` 赛程（329 小项）作主模型训练与基准预测 | 补充 LA28 公开调整项目（+16～+22 小项）情景敏感性对比 |
| 历史与特殊 NOC | 历史承继映射统一现代 NOC；破零统计剔除 `AIN/EOR` 等非主权实体；2028 基准延续 2024 格局 | 单设“俄罗斯/ROC 回归情景”并对比剔除前后榜单 |
| 训练时间窗 | 剔除 1906 届间会；以 1988–2024 现代周期为主训练窗 + 时间衰减权重 | 敏感性检验对比 `1960+`、`1984+`、`1992+` 窗口及是否加抵制虚拟变量 |
| 团体计牌口径 | 总奖牌/金牌预测以 `medal_counts.csv` 为准；分项统计用 `athletes.csv` 按 `(Year, NOC, Canonical_Sport, Event, Medal)` 去重 | 记录并核验双表残差（含同国包揽/并列铜牌） |
| 名帅效应识别 | 残差结构断点初筛 + SCM/DID 因果量化 + 郎平/卡罗利真值检验 | 变换断点阈值 $Z \in \{1.8, 2.0, 2.5\}$ 与时间安慰剂检验 |

### 绘制的图像和对比表格
- 表：`敏感性窗口与情景对比表`（比较不同训练窗、时间衰减因子 $\gamma$、LA28 设项情景及俄罗斯回归情景下美国/中国等 Top 10 预测差异）；
- 图：`东道主三阶段生命周期效应图`（展示前-中-后三届的金牌与总牌分布及回落幅度）。

---

## 1. 总体建模框架

```text
官方 5 个原始 CSV (data/raw/)
   │
   ▼
[步骤 A: 数据清洗与三维面板构建 (preprocess.py)]
   ├─ 清除 \xa0、修复 cp1252 编码、剔除 1906 届间会与停办届次
   ├─ Sport 名称跨代统一 + 2024 逗号拼接项目按 Event 拆分
   └─ 统一现代 NOC 映射 + 团体奖牌去重校验 → data/processed/
   │
   ├──────────────────────────────────────────────────────────────┐
   ▼                                                              ▼
[问题一：奖牌预测、破零突破与项目结构]                     [问题二：名帅效应识别与投资]
 ├─ 1C: 双向固定效应对数模型 → 项目弹性/RCA/HHI/东道主选项目     ├─ Stage 1: 扣除主效应后的残差 Z 断点筛查
 ├─ 1A: 负二项GLM + Ridge + GBDT 集成预测 + Conformal Bootstrap 95% PI  ├─ Stage 2: SCM + Staggered DID + 郎平/卡罗利双真值核验
 └─ 1B: L2校准逻辑回归 + Poisson-Binomial DP 破零数量与赔率      └─ Stage 3: 三梯队 CIOS 评分 → 3 国选品与增量估计
   │                                                              │
   └──────────────────────────┬───────────────────────────────────┘
                              ▼
             [问题三：原创洞见与 NOC 战略启示]
              ├─ 洞见1: HHI 集中度 vs 项目变动脆弱度四象限
              ├─ 洞见2: 东道主遗产保留率 (LRR) 生命周期模型
              └─ 洞见3: 性别平权进程与女子夺牌效率红利 (FME)
                              │
                              ▼
             [灵敏度分析与滚动回测检验 → 论文与图表交付]
```

---

## 2. 数据处理方案

### 2.1 原始附件实测盘点

| 文件名 | 规模（行×列） | 编码 | 缺失值 | 关键覆盖范围与实测异常 |
| :--- | :---: | :---: | :---: | :--- |
| `data_dictionary.csv` | 50 × 3 | `cp1252` | 48 | 字段与备注说明（含 `S1`–`S5` 注释与 1906 说明） |
| `summerOly_medal_counts.csv` | 1,435 × 7 | `utf-8` | 0 | 1896–2024 共 30 届（无 1906），原表 210 个 NOC，**49 个含尾部 `\xa0`** |
| `summerOly_hosts.csv` | 35 × 2 | `utf-8` | 0 | 1896–2032，含 `\xa0`、3 届停办（1916/1940/1944）及 2020 延期括号文本 |
| `summerOly_programs.csv` | 74 × 35 | `cp1252` | 49 | 1896–2024（**无 2028 列**），含 `1906*`、`•` 符号及底部 3 行汇总行 |
| `summerOly_athletes.csv` | 252,565 × 9 | `utf-8` | 0 | 1896–2024 共 31 届（含 1906 年 1,733 行），234 NOC、1,193 Team、76 原始 Sport |

### 2.2 6 大数据清洗与标准化规则

1. **字符与编码清洗**：
   - `programs.csv` 与 `data_dictionary.csv` 使用 `encoding='cp1252'`（或 `latin1`）读取；所有表文本列执行 `.str.replace('\xa0', ' ', regex=False).str.strip()`。
   - `programs.csv` 剔除 `Sport` 为 `Total events`、`Total disciplines`、`Total sports` 的 3 行汇总行，删除 `1906*` 列，将表演项目标识 `•` 与缺失值统一转为 `0.0`。
2. **停办与届间会处理**：
   - `hosts.csv` 剔除 `Cancelled` 记录（1916, 1940, 1944），正则剥离 `(postponed...)` 后提取主办城市与主办国，映射到标准 `NOC`。
   - `athletes.csv` 剔除 `Year == 1906`（1,733 行），保持与 `medal_counts.csv` 的 30 届正式夏奥会完全对齐。
3. **`Sport` 跨代名称统一与 2024 多项目字符串拆分（关键修复）**：
   - 实测发现 2020 起部分分项从大项中拆出独立命名，2024 年还出现兼项运动员的逗号拼接字符串（如 `'Cycling Road, Cycling Track'`）。必须按如下规则生成统一标准项目列 `Canonical_Sport`：
     - 若 `Sport` 包含逗号（仅 2024 出现的 6 类兼项字符串），先依据 `Event` 关键词判定主属大项（如 `Event` 含 `Cycling`/`Road`/`Track`/`Mountain`/`BMX` 归入 `Cycling`；含 `3x3` 归入 `3x3 Basketball`；含 `Marathon Swimming` 归入 `Marathon Swimming`；无法单义拆分的按 `Event` 精确映射）；
     - 跨届并名映射（保障 1896–2024 纵向时间序列连续）：
       - `Artistic Gymnastics`, `Rhythmic Gymnastics`, `Trampolining`, `Trampoline Gymnastics` → 保留细分用于分项分析，同时在粗粒度大项表按需要聚合或统一 `Trampolining` ↔ `Trampoline Gymnastics`；
       - `Cycling Road`, `Cycling Track`, `Cycling Mountain Bike`, `Cycling BMX Racing`, `Cycling BMX Freestyle` → 统一归并或映射到 `Cycling`（视分析层级保留 `Canonical_Sport` 与 `Sub_Discipline` 两级键）；
       - `Canoe Slalom`, `Canoe Sprint` → `Canoeing`；`Artistic Swimming` ↔ `Synchronized Swimming`；`Equestrian` ↔ `Equestrianism`；`Baseball`, `Softball`, `Baseball/Softball` 统一映射为 `Baseball/Softball`。
4. **NOC 与历史国家映射**：
   - 建立 `Country_Name_Clean -> NOC` 权威对照表，并处理常见 IOC 代码别名或历史承继：如西德/东德分离期与 1992 后统一 `GER`、苏联（`URS`）→独联体（`EUN`）→俄罗斯（`RUS`）/（`ROC`）独立历史标签。
   - 定义特殊/非主权实体集合：$\mathcal{N}_{\text{special}} = \{\text{AIN}, \text{EOR}, \text{ROC}, \text{EUN}, \text{IOA}, \text{MIX}, \text{ANZ}, \text{BOH}, \text{ZZX}\}$。
5. **团体项目去重**：
   - 从 `athletes.csv` 提取项目级奖牌时，先按 `(Year, NOC, Canonical_Sport, Event, Medal)` 去重（其中 `Medal != 'No medal'`）；对同一事件中因历史同国双队或并列铜牌引起的差异，通过 `medal_counts.csv` 进行校验记录。
6. **防数据泄露原则**：
   - 特征工程中所有历史滞后特征、滑动均值与累计特征仅使用 $t' < t$ 的过去届次数据；`StandardScaler` 等预处理变换器严格仅在训练折内 `fit`，再对验证/测试集 `transform`。

### 2.3 直接变量与核心派生特征表

| 类别 | 变量/特征 | 计算口径与物理意义 |
| :--- | :--- | :--- |
| **直接观测变量** | $G_{c,t}, S_{c,t}, B_{c,t}, T_{c,t}$ | 国家 $c$ 在第 $t$ 届的官方金/银/铜/总奖牌数（来自 `medal_counts`） |
| **直接观测变量** | $E^{\text{prog}}_{s,t}$ | 第 $t$ 届项目 $s$ 设置的小项（Events）总数（来自 `programs`） |
| **直接观测变量** | $A_{c,t}, N^{\text{entries}}_{c,t}, S^{\text{count}}_{c,t}$ | 国家 $c$ 第 $t$ 届参赛运动员人数、参赛人次、覆盖大项数（来自 `athletes`） |
| **派生滞后特征** | $\tilde{G}_{c,t}^{\text{ema}}, \tilde{T}_{c,t}^{\text{ema}}$ | 基于 $t' < t$ 历届奖牌的指数加权移动平均（衰减因子 $\gamma \in (0,1)$，基准 $\gamma=0.65$） |
| **派生动量特征** | $\Delta T_{c,t-4}, \sigma_{c,t-12:t-4}$ | 上一届较上上届的奖牌增量与近三届奖牌波动率 |
| **派生规模与效率** | $r^{\text{conv}}_{c,t-4}, f^{\text{fem}}_{c,t-4}$ | 上届人均夺牌转化率 $T_{c,t-4}/A_{c,t-4}$ 与女性参赛占比 |
| **东道主三阶段** | $H_{c,t}^{\text{pre}}, H_{c,t}, H_{c,t}^{\text{post}}$ | 东道主前 1 届（$t+4$ 主办）、当届主办（$t$ 主办）、后 1 届（$t-4$ 主办）指示变量 |
| **项目曝光特征** | $M_{c,t}^{\text{exp}}$ | 国家 $c$ 历史活跃项目在当届 $t$ 设项总池中的加权占比，反映赛程变动冲击 |
| **政治抵制特征** | $B_t$ | 1980/1984 冷战抵制届次指示变量（当纳入 1988 年以前数据时启用） |

---

## 3. 符号说明

| 符号 | 含义 | 类型/单位 |
| :--- | :--- | :--- |
| $\mathcal{C}, \mathcal{S}, \mathcal{T}$ | 代表团集合、标准体育大项集合、夏奥会正式届次集合 | 离散集合 |
| $\mathcal{Z}_t$ | 截至第 $t-4$ 届从未获得过奥运奖牌且在第 $t$ 届参赛的主权国家集合 | 离散集合 |
| $G_{c,t}, T_{c,t}$ | 代表团 $c$ 在第 $t$ 届获得的金牌数与总奖牌数 | 非负整数（枚） |
| $M_{c,s,t}, G_{c,s,t}$ | 代表团 $c$ 在第 $t$ 届项目 $s$ 去重后的总奖牌数与金牌数 | 非负整数（枚） |
| $E^{\text{prog}}_{s,t}, N_t^{\text{events}}$ | 第 $t$ 届项目 $s$ 的小项数及当届奥运总小项数（2024 年为 329） | 正整数（项） |
| $H_{c,t}^{\text{pre}}, H_{c,t}, H_{c,t}^{\text{post}}$ | 东道主赛前、当届、赛后三阶段二元指示变量 | $\{0, 1\}$ |
| $\mathbf{x}_{c,t}$ | 国家 $c$ 第 $t$ 届的 $d$ 维特征向量（严格仅含 $t' < t$ 及当届赛程已知特征） | $\mathbb{R}^d$ |
| $w_1, w_2, w_3$ | 负二项 GLM、岭回归与梯度提升树的三模型凸集成权重 | $[0, 1], \sum w_m = 1$ |
| $p_{i,t}$ | 零奖牌国 $i \in \mathcal{Z}_t$ 在第 $t$ 届首次夺牌的概率 | $[0, 1]$ |
| $K_t$ | 第 $t$ 届首次夺牌的主权国家总数（$K_t = \sum_{i \in \mathcal{Z}_t} Z_{i,t}$） | 非负整数（个） |
| $\text{RCA}_{c,s,t}, \text{HHI}_{c,t}$ | 国家 $c$ 在项目 $s$ 的显示性比较优势指数与奖牌集中度（赫芬达尔指数） | 无量纲 |
| $r_{c,s,t}, Z_{c,s,t_0}$ | 扣除国家–年份与东道主效应后的项目残差与结构断点阶跃 $Z$ 统计量 | 无量纲 |
| $\text{CIOS}_{c,s}$ | 名帅投资机会综合评分（Coach Investment Opportunity Score） | $[0, 1]$ |
| $\text{LRR}_c, \text{FME}_c$ | 东道主遗产保留率（Legacy Retention Rate）与女性夺牌效率比 | 无量纲 |

---

## 4. 问题一模型

### 4.1 子任务 1A：奖牌榜集成预测与不确定性量化模型

#### 问题目标
建立能够准确预测各参赛国金牌数 $G_{c,t}$ 与总奖牌数 $T_{c,t}$ 的时间序列面板模型，评估回测精度并给出 2028 洛杉矶奥运会完整预测榜（含 95% 预测区间）以及相对 2024 年的升降态势排名。

#### 模型假设
1. **奖牌计数分布假设**：国家奖牌数为非负整数且存在过离散（方差显著大于均值），适宜采用负二项回归（NB2）结合非线性树模型与线性正则化模型进行互补集成。
2. **现代结构稳定性假设**：1988 年之后冷战抵制结束且参赛格局稳定，近 10 届数据（1988–2024）作为核心训练窗口能兼顾样本量与现代竞争力结构一致性。
3. **2028 赛程与参赛事态基准假设**：主预测假定 2028 赛程总数基准为 $N_{2028}^{\text{events}} = 329$（东道主优势调整与 LA28 新增项目在敏感性情景中单独检验），2028 活跃参赛代表团格局延续 2024。

#### 数学模型

**1. 核心特征构造（对任意目标届 $t$，仅使用 $t'<t$ 与已知东道主/设项数）**
对目标 $Y_{c,t} \in \{G_{c,t}, T_{c,t}\}$，定义指数衰减历史表现（衰减率 $\gamma = 0.65$）：
$$\tilde{Y}_{c,t}^{\text{ema}} = \frac{\sum_{k=1}^{K} \gamma^{k-1} Y_{c,t-4k} \cdot \mathbb{I}(c \text{ participated at } t-4k)}{\sum_{k=1}^{K} \gamma^{k-1} \cdot \mathbb{I}(c \text{ participated at } t-4k)}, \quad K=4$$
并构造最近一届值 $Y_{c,t-4}$、动量 $\Delta Y_{c,t-4} = Y_{c,t-4} - Y_{c,t-8}$、三届标准差 $\sigma_{c,t}^{(3)}$、滞后代表团规模 $\log(1+A_{c,t-4})$、滞后覆盖大项数 $S_{c,t-4}^{\text{count}}$、滞后转化率 $Y_{c,t-4}/(A_{c,t-4}+1)$、女性占比 $f_{c,t-4}^{\text{fem}}$、历史夺牌届数占比、三阶段东道主变量 $(H_{c,t}^{\text{pre}}, H_{c,t}, H_{c,t}^{\text{post}})$，以及项目曝光度：
$$M_{c,t}^{\text{exp}} = \sum_{s \in \mathcal{S}} \left( \frac{\sum_{k=1}^{3} M_{c,s,t-4k}}{\sum_{s' \in \mathcal{S}} \sum_{k=1}^{3} M_{c,s',t-4k} + \epsilon} \right) E_{s,t}^{\text{prog}}$$

**2. 三基模型与凸加权集成**
- **基模型 $M_1$（负二项广义线性模型 NB-GLM）**：假设 $Y_{c,t} \sim \text{NB}(\mu_{c,t}, \alpha)$，对数连接函数：
  $$\log \mu_{c,t}^{(1)} = \beta_0 + \mathbf{x}_{c,t}^\top \boldsymbol{\beta}, \quad \text{Var}(Y_{c,t}) = \mu_{c,t}^{(1)} + \alpha (\mu_{c,t}^{(1)})^2$$
- **基模型 $M_2$（对数空间岭回归 Ridge）**：
  $$\hat{\boldsymbol{\theta}}_{\text{ridge}} = \arg\min_{\boldsymbol{\theta}} \sum_{(c,t) \in \mathcal{D}_{\text{train}}} \left(\log(1+Y_{c,t}) - \theta_0 - \mathbf{x}_{c,t}^\top \boldsymbol{\theta}\right)^2 + \lambda \|\boldsymbol{\theta}\|_2^2$$
  反变换修正偏差后得 $\hat{Y}_{c,t}^{(2)} = \max\left(0, \exp(\hat{z}_{c,t} + \tfrac{1}{2}\hat{\sigma}_z^2) - 1\right)$。
- **基模型 $M_3$（梯度提升回归树 GBRT / `GradientBoostingRegressor`）**：采用 Huber 损失或最小二乘损失捕获东道主与参赛规模的非线性交互，输出 $\hat{Y}_{c,t}^{(3)} = \max(0, f_{\text{GBRT}}(\mathbf{x}_{c,t}))$。

- **凸加权集成（目标函数）**：通过时间滚动验证（回测届次 $\mathcal{T}_{\text{val}} = \{2012, 2016, 2020, 2024\}$），最小化加权验证 RMSE 求解最优权重 $\mathbf{w}=(w_1, w_2, w_3)^\top$：
  $$\min_{\mathbf{w}} \sum_{t \in \mathcal{T}_{\text{val}}} \sum_{c} \left( Y_{c,t} - \sum_{m=1}^{3} w_m \hat{Y}_{c,t}^{(m)} \right)^2 \quad \text{s.t.} \quad \sum_{m=1}^{3} w_m = 1, \; w_m \ge 0$$

**3. 物理边界与全球奖牌守恒后校准（约束条件）**
1. 非负与单调逻辑约束：$\hat{G}_{c,t}^{\text{cal}} \ge 0$ 且 $\hat{T}_{c,t}^{\text{cal}} \ge \hat{G}_{c,t}^{\text{cal}}$；
2. 全球守恒比例校准（2028 年基准总小项 $N_{2028}^{\text{events}} = 329$，历史总牌/总金比 $\hat{\rho}_{T/G}$ 取近三届均值约 3.168）：
   $$\hat{G}_{c,2028}^{\text{final}} = \hat{G}_{c,2028}^{\text{raw}} \cdot \frac{N_{2028}^{\text{events}}}{\sum_{c'} \hat{G}_{c',2028}^{\text{raw}}}, \quad \hat{T}_{c,2028}^{\text{final}} = \max\left(\hat{G}_{c,2028}^{\text{final}},\; \hat{T}_{c,2028}^{\text{raw}} \cdot \frac{\hat{\rho}_{T/G} N_{2028}^{\text{events}}}{\sum_{c'} \hat{T}_{c',2028}^{\text{raw}}}\right)$$

**4. 不确定性量化（异方差残差自助法 + Split Conformal 校准）**
由于强国方差远高于弱国，建立带异方差尺度函数的标准化残差：
$$e_{c,t} = \frac{Y_{c,t} - \hat{Y}_{c,t}}{\hat{s}(\hat{Y}_{c,t})}, \quad \hat{s}(\hat{y}) = \sqrt{a + b \cdot \hat{y}}$$
其中 $(a,b)$ 在训练残差平方 $r_{c,t}^2$ 上对 $\hat{y}$ 非负线性回归拟合。对 $B=2000$ 次有放回自助重采样（固定随机种子 `42`），叠加残差重抽样与参数扰动后，再用最近一届留出验证集（2024）的绝对标准化残差 $\alpha = 0.05$ 分位数 $q_{0.95}$ 进行共形宽度校准：
$$\text{PI}_{0.95}(Y_{c,2028}) = \left[\max\left(0,\; \hat{Y}_{c,2028}^{\text{final}} - q_{0.95}\hat{s}(\hat{Y}_{c,2028})\right),\; \hat{Y}_{c,2028}^{\text{final}} + q_{0.95}\hat{s}(\hat{Y}_{c,2028})\right]$$
并直接由 $B$ 条模拟样本给出各国进步/退步概率：
$$P(\text{Improve}_c) = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\left(Y_{c,2028}^{(b)} > Y_{c,2024}\right), \quad P(\text{Decline}_c) = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\left(Y_{c,2028}^{(b)} < Y_{c,2024}\right)$$

#### 求解算法与实现要点
- **库依赖**：`statsmodels.api` (`NegativeBinomial` / `GLM`), `sklearn.linear_model.RidgeCV`, `sklearn.ensemble.GradientBoostingRegressor`, `scipy.optimize.minimize(method='SLSQP')`。
- **滚动回测步骤**：对 $t_{\text{val}} \in \{2012, 2016, 2020, 2024\}$，严格用 $[1988, t_{\text{val}}-4]$ 数据 `fit` scaler 与三个基模型，预测 $t_{\text{val}}$ 并汇总外推残差；用 SLSQP 求凸组合权重；全量 $[1988, 2024]$ 重新拟合预测 2028 并生成 2000 次 Bootstrap 分布。
- **时间复杂度**：样本行约 $200 \times 10 = 2000$ 行，单次训练与 2000 次残差采样可在数秒内收敛。
- **校验方法**：检查回测届次 95% 区间真实覆盖率 $\text{PICP}_{0.95} \in [0.90, 0.98]$，检查所有预测值满足 $T_{c,2028} \ge G_{c,2028} \ge 0$ 及总金牌守恒误差 $< 10^{-6}$。

---

### 4.2 子任务 1B：零奖牌国家首牌突破模型

#### 问题目标
在全部截至 2024 年从未获得奥运奖牌的主权参赛国（实测 66 个 NOC）中，估计各代表团在 2028 年首获奥运奖牌的概率 $p_{i,2028}$，进而精确计算 2028 届首次夺牌国家总数 $K_{2028}$ 的期望、95% 置信区间与赔率（Odds）。

#### 模型假设
1. **条件独立假设**：在给定各自代表团参赛规模与项目分布特征下，各零奖牌国能否在 2028 年实现首牌突破条件独立（全球仅个别冷门小项有极端竞争耦合，一阶独立近似充分）。
2. **主权代表团口径**：统计与建模严格排除 `AIN, EOR, ROC, EUN, IOA, MIX` 等特殊代码。

#### 数学模型

**1. 离散时间生存 / L2 正则化逻辑回归**
构建历史上在每一届 $t \in [1988, 2024]$ 尚处于“零奖牌风险集 $\mathcal{Z}_t$”中的 `(国家 i, 届次 t)` 面板样本，目标标签 $Z_{i,t} \in \{0,1\}$（该届是否首次夺牌；历届实测每届破零 3–16 个不等，正类占比约 5%–10%）。特征向量 $\mathbf{u}_{i,t}$ 包含：
- 最近一届参赛人数 $\log(1+A_{i,t-4})$、参赛人次 $\log(1+N_{i,t-4}^{\text{entries}})$、规模增长率 $\Delta \log A_{i,t-4}$；
- 覆盖大项数 $S_{i,t-4}^{\text{count}}$、累计参赛届数（经验积累）$\log(1+\tau_{i,t})$；
- **个人对抗/计量项目参赛占比**（因中小国在拳击、摔跤、柔道、跆拳道、举重及田径单项中远比集体球类更易凭单个天才实现破零）及女性选手占比。

采用带 `class_weight='balanced'` 与 L2 惩罚的逻辑回归，并在时间滚动折上进行 Platt / Sigmoid 校准校正先验偏移，使得校准后的平均预测概率与历史平均破零率一致：
$$\text{logit}(p_{i,t}) = \alpha_0 + \mathbf{u}_{i,t}^\top \boldsymbol{\alpha}, \quad \hat{p}_{i,t}^{\text{cal}} = \sigma\left(a \cdot \text{logit}(\hat{p}_{i,t}) + b\right)$$

**2. 泊松-二项分布（Poisson-Binomial）精确计数推导**
设 2028 年风险集为 $\mathcal{Z}_{2028}$（$N = |\mathcal{Z}_{2028}| = 66$），各独立伯努利变量 $Z_i \sim \text{Bernoulli}(\hat{p}_{i,2028}^{\text{cal}})$，总破零国家数 $K_{2028} = \sum_{i=1}^{N} Z_i$ 服从泊松-二项分布。通过一维卷积动态规划精确递推分布律 $P(K_{2028}=k)$：
- 初始化：$P_0(0) = 1$，$P_0(k) = 0 \; (k \ge 1)$；
- 对 $i = 1, \dots, N$ 递推：
  $$P_i(k) = (1 - p_i) P_{i-1}(k) + p_i P_{i-1}(k-1), \quad k = 0, \dots, i$$
从而解析得到：
$$\mathbb{E}[K_{2028}] = \sum_{i=1}^{N} p_i, \quad \text{Var}(K_{2028}) = \sum_{i=1}^{N} p_i(1-p_i)$$
及任意区间或阈值的精确赔率（例如至少 $k_0$ 国破零，或单个国家 $i$ 破零的赔率）：
$$\text{Odds}(K_{2028} \ge k_0) = \frac{P(K_{2028} \ge k_0)}{1 - P(K_{2028} \ge k_0)}, \quad \text{Odds}(Z_i=1) = \frac{p_i}{1 - p_i}$$

#### 求解算法与校验
- **实现工具**：`sklearn.linear_model.LogisticRegression` + `sklearn.calibration.CalibratedClassifierCV`（按时间折交叉）+ `numpy` 动态规划（复杂度 $O(N^2)$，对于 $N=66$ 仅 4,356 次运算）。
- **双通道校验**：用 $M = 100,000$ 次独立蒙特卡洛伯努利采样核验 DP 得到的 PMF 均值、方差与分位数，误差需 $< 10^{-3}$；并用 2016/2020/2024 历史零奖牌队列回测检验期望预测值 vs 实际破零数（2020 实际 2 主权国/含特殊 4、2024 实际 4 主权国）。

---

### 4.3 子任务 1C：SDE 项目结构与东道主选项目效应

#### 问题目标
依据 Sport–Discipline–Event 体系，探究奥运设项数量与结构对各国奖牌产出的影响，量化识别各国最核心的优势大项及其成因，并剥离测量“一般主场优势”与“东道主增选优势项目”的独立贡献。

#### 数学模型

**1. 国家–项目–年份双向固定效应对数回归**
在 `Canonical_Sport` 层面构建面板样本 $(c, s, t)$（$t \in [1988, 2024]$），建立如下固定效应模型：
$$\log(1 + M_{c,s,t}) = \beta_1 \log(E^{\text{prog}}_{s,t}) + \beta_2 H_{c,t} + \beta_3 \left(H_{c,t} \cdot I^{\text{new}}_{s,t}\right) + \beta_4 \log(1 + A_{c,s,t}) + \mu_{c,s} + \tau_t + \varepsilon_{c,s,t}$$
其中：
- $I^{\text{new}}_{s,t} = \mathbb{I}(E^{\text{prog}}_{s,t} > 0 \text{ 且 } E^{\text{prog}}_{s,t-4} = 0)$ 或显著扩项指示变量，捕捉当届新引入/恢复的项目；
- $\beta_1$ 度量项目设项数量弹性；$\beta_2$ 度量东道主在常规大项上的一般主场红利；$\beta_3$ 专门度量**东道主选项目带来的额外边际增量**；
- $\mu_{c,s}$ 为“国家×项目”交互固定效应（吸收历史传统底蕴），$\tau_t$ 为届次时间固定效应，标准误按 `(NOC, Sport)` 聚类稳健估计。

**2. 各国核心优势项目识别指标**
对重点国家 $c$ 与项目 $s$（取近四届 2012–2024 累积窗口），同时计算绝对贡献与相对比较优势：
- **奖牌贡献份额**：$w_{c,s} = \frac{\sum_t M_{c,s,t}}{\sum_{s'} \sum_t M_{c,s',t}}$；
- **显示性比较优势（RCA）**：
  $$\text{RCA}_{c,s} = \frac{\sum_t M_{c,s,t} / \sum_{s',t} M_{c,s',t}}{\sum_{c',t} M_{c',s,t} / \sum_{c',s',t} M_{c',s',t}}$$
  $\text{RCA}_{c,s} > 1$ 表示该国在该项目拥有超越世界平均水平的比较优势；结合每小项参赛人数 $A_{c,s,t}$ 与项目自身设项规模 $E^{\text{prog}}_{s,t}$（如游泳 37 项、田径 48 项 vs 足球仅 2 项）解释“为什么”。
- **奖牌结构集中度（赫芬达尔指数）**：$\text{HHI}_c = \sum_{s \in \mathcal{S}} w_{c,s}^2 \in (0, 1]$。

#### 求解算法与校验
- 使用 `statsmodels.api` / 去中心化（Within Transformation）OLS 求解双向固定效应，并结合 2020 东京（棒垒球/空手道）和 2024 巴黎（霹雳舞）直接统计东道主新增项目得牌实证与 2028 LA 情景测算。

---

## 5. 问题二模型：“名帅效应”实证识别、贡献量化与三国投资建议

#### 问题目标
在官方数据不含“教练”字段的约束下，构造统计与准实验识别框架检测可能源于“名帅效应”的项目成绩突变，通过历史真值案例验证并量化该效应对奖牌数的平均贡献，最终选出 3 个国家推荐具体投资项目及量化预期收益。

#### 模型假设
1. **外生突变识别假设**：若某国在某项目上短期内发生无法被“本国同期整体奖牌趋势、项目设项扩容、东道主红利”解释的持续性奖牌跃升，则高度指向项目级外生干预（典型即高水平名帅引入或体制/训练方法革新）。
2. **双期持续性假设**：真正由“名帅效应”带动的跃升通常在引入后持续 1–2 个奥运周期（而非单届偶然运气），据此过滤单届孤立噪声。

#### 三阶段数学模型

**1. Stage 1：去混杂残差提取与结构断点检验**
首先对全部 `(c, s, t)`（$t \ge 1980$）拟合不含“国家×项目”历史未来信息的基线期望奖牌模型：
$$\hat{M}_{c,s,t}^{\text{base}} = \exp\left(\hat{\gamma}_0 + \hat{\gamma}_1 \log E_{s,t}^{\text{prog}} + \hat{\gamma}_2 H_{c,t} + \hat{\gamma}_3 \log(1+A_{c,s,t}) + \hat{\alpha}_{c,t}^{\text{other}}\right) - 1$$
其中 $\hat{\alpha}_{c,t}^{\text{other}} = \log\left(1 + T_{c,t} - M_{c,s,t}\right)$ 捕捉国家 $c$ 在第 $t$ 届**除项目 $s$ 之外**的整体实力与经费/状态同步变化（防止把全团整体爆发误判为某单一项目名帅效应！）。
得到项目超额残差 $r_{c,s,t} = M_{c,s,t} - \hat{M}_{c,s,t}^{\text{base}}$。

对每个候选时点 $t_0 \in [1984, 2020]$，比较前窗 $[t_0-12, t_0-4]$（$n_{\text{pre}}$ 届）与处理后窗 $[t_0, t_0+4]$（$n_{\text{post}}$ 届）的残差均值阶跃：
$$Z_{c,s,t_0} = \frac{\bar{r}_{c,s,\text{post}} - \bar{r}_{c,s,\text{pre}}}{\sqrt{s_{c,s}^2 \left(\frac{1}{n_{\text{pre}}} + \frac{1}{n_{\text{post}}}\right) + \epsilon_0}}$$
满足**断点筛查判定规则**：$Z_{c,s,t_0} > 2.0$、实际奖牌跃升 $\bar{M}_{\text{post}} - \bar{M}_{\text{pre}} \ge 1.5$ 枚（或由 0 突破至 $\ge 1$ 枚）、且 $t_0$ 非该国东道主年份（或扣除东道主后仍显著）。

**2. Stage 2：合成控制法（SCM）+ 多期双重差分（DID）量化贡献与双真值验证**
- **合成控制法（个体案例与真值校验）**：对每个目标处理单元 $(c^*, s^*, t_0)$（重点验证：**中国女排 1996/2016、美国女排 2008、罗马尼亚女子体操 1976、美国女子体操 1984/2004**），在未出现断点的同项目其他国家供体池 $\mathcal{D}_{s^*}$ 中求解最优凸权重 $\mathbf{v} = (v_j)_{j \in \mathcal{D}_{s^*}}$：
  $$\min_{\mathbf{v}} \sum_{t < t_0} \left( M_{c^*, s^*, t} - \sum_{j \in \mathcal{D}_{s^*}} v_j M_{j, s^*, t} \right)^2 \quad \text{s.t.} \quad \sum_{j \in \mathcal{D}_{s^*}} v_j = 1, \; v_j \ge 0$$
  计算平均处理效应（ATT）：
  $$\widehat{\text{ATT}}_{c^*, s^*} = \frac{1}{|\mathcal{T}_{\text{post}}|} \sum_{t \ge t_0} \left( M_{c^*, s^*, t} - \sum_{j \in \mathcal{D}_{s^*}} v_j^* M_{j, s^*, t} \right)$$
  并通过对供体池国家逐一做安慰剂试验（In-space Placebo Test）计算经验 $p$ 值：$p = \frac{\#\{j \in \mathcal{D}_{s^*} : \text{RMSPE}_{\text{post}}/\text{RMSPE}_{\text{pre}} \ge \text{Ratio}_{c^*}\}}{|\mathcal{D}_{s^*}| + 1}$。
- **多期双重差分（Staggered DID，估计总体平均贡献）**：将 Stage 1 识别出的全样本显著事件集合 $\hat{\mathcal{E}}_{\text{coach}}$ 记入处理指示变量 $D_{c,s,t} = \mathbb{I}(t \in [t_0, t_0+8] \text{ for } (c,s,t_0) \in \hat{\mathcal{E}}_{\text{coach}})$，拟合：
  $$M_{c,s,t} = \delta_{\text{coach}} D_{c,s,t} + \theta_1 E_{s,t}^{\text{prog}} + \theta_2 H_{c,t} + \theta_3 \log(1+A_{c,s,t}) + \eta_{c,s} + \nu_{c,t} + \varepsilon_{c,s,t}$$
  $\hat{\delta}_{\text{coach}}$ 即为“名帅效应”平均每届带来的总奖牌净贡献（对 $G_{c,s,t}$ 同样估计金牌净贡献 $\hat{\delta}_{\text{coach}}^{\text{gold}}$）。

**3. Stage 3：三国定向名帅投资选择与量化收益预测**
设计纯数据驱动的**名帅投资机会评分 $\text{CIOS}_{c,s}$**，筛选“既有参赛人才基盘和项目奖牌池、但奖牌转化效率显著低于潜力且无近两届饱和”的优质标的项目：
$$\text{CIOS}_{c,s} = 0.30 \cdot \tilde{E}_{s,2024} + 0.30 \cdot \tilde{A}_{c,s,2024} + 0.25 \cdot \text{Headroom}_{c,s} + 0.15 \cdot \text{Gap}_{c,s}^{\text{conv}}$$
其中：
- $\tilde{E}_{s,2024}$ 为项目 $s$ 的归一化设项奖牌池规模；
- $\tilde{A}_{c,s,2024}$ 为国家 $c$ 在项目 $s$ 近两届的平均参赛人数归一化分值（确保有选手可教）；
- $\text{Headroom}_{c,s} = 1 - \frac{\bar{M}_{c,s,2020:2024}}{\max(1, \text{Cap}_{c,s})}$（排除已近垄断满额的项目，例如中国乒乓球/跳水不纳入推荐）；
- $\text{Gap}_{c,s}^{\text{conv}}$ 为国家 $c$ 在该项目的转化效率相对世界 Top 25% 水平的折损缺口。

按梯队代表性原则选取 **3 个典型代表团**：
1. **第一梯队争冠东道主（如 美国 `USA` 或 中国 `CHN`）**：备战 2028 冲击榜首，补强高设项池但近期转化效率偏低的重点分项；
2. **第二梯队上升强国（如 巴西 `BRA` 或 法国 `FRA` / 英国 `GBR`）**：具备完善体教基础但存在明显传统弱项/断层项目；
3. **第三梯队人口/潜力新兴国（如 印度 `IND` 或 墨西哥 `MEX`）**：参赛规模庞大但转化率极低、单靠名帅即可实现从“0/1 牌”向多牌突破。
（最终 3 个国家及各自榜首推荐项目由代码根据上述客观 $\text{CIOS}_{c,s}$ 公式计算锁定，并利用同梯队同项目历史的 $\widehat{\text{ATT}}$ 分层均值与置信区间量化预期增牌数。）

#### 求解算法与校验
- 使用 `scipy.optimize.minimize(..., method='SLSQP')` 求解 SCM 单纯形权重；使用 `statsmodels` OLS + 双向去中心化求解 Staggered DID。
- 校验标准：郎平（中国女排/美国女排）与卡罗利（罗马尼亚/美国女子体操）至少 3/4 个检验周期呈现正向显著 $\widehat{\text{ATT}}$；安慰剂检验在主要案例上实现 $p < 0.10$。

---

## 6. 问题三模型：原创洞见与国家奥委会（NOC）战略启示

基于前两问模型输出与历史细粒度数据，构建 3 个相互印证的定量原创洞见模型：

1. **洞见一：奖牌结构集中度（$\text{HHI}_c$）与赛程变动脆弱性矩阵**
   - 构造各国面对项目裁减/变动时的**脆弱度指数**：$V_c = \sum_{s \in \mathcal{S}} w_{c,s} \cdot \text{CV}(E^{\text{prog}}_{s, 2000:2024})$，与集中度 $\text{HHI}_c$ 联合划分“多极稳健型 / 单核高危型 / 专精突破型 / 潜力孵化型”四象限。
   - **战略启示**：高度偏科（高 HHI 且高 $V_c$）的代表团一旦遭遇优势小项削减（如举重小项从 2016 的 15 项砍至 2024 的 10 项），奖牌榜将出现系统性震荡，奥委会必须提前一至两届通过“名帅引智”布局多元化项目。

2. **洞见二：东道主三阶段生命周期与“遗产保留率（LRR）”**
   - 定义每届东道主的**遗产保留率**：
     $$\text{LRR}_c = \frac{T_{c, t_{\text{host}}+4} - T_{c, t_{\text{host}}-4}}{T_{c, t_{\text{host}}} - T_{c, t_{\text{host}}-4}}$$
   - 实证均值显示约 50% 的奖牌增量会在赛后留存，但不同国家分化巨大（英国 2016 继续增长而希腊 2008 大幅崩塌）。揭示“重场馆硬件、轻人才梯队”导致遗产骤降的机制，为 2024 巴黎赛后的法国与 2028 洛杉矶周期的美国提供资源平滑建议。

3. **洞见三：性别平权进程与“女性夺牌效率红利（FME）”**
   - 实测显示夏奥会女性参赛人次占比从 1988 年 **29.43%** 跃升至 2024 年 **49.10%**（几乎 50:50）。定义各国**女性相对夺牌效率**：
     $$\text{FME}_c = \frac{T_{c}^{\text{female}} / A_{c}^{\text{female}}}{T_{c}^{\text{male}} / A_{c}^{\text{male}} + \epsilon}$$
   - 检验 $\text{FME}_c$ 与国家近年来奖牌增长速度的相关性，揭示在女性参赛接近平权而部分新兴代表团仍重男轻女的结构性洼地中，重点投资女子个人项目是中小国家实现高 ROI 跃升的“蓝海杠杆”。

---

## 7. 灵敏度分析与检验方案

| 检验维度 | 扰动设定 | 评估观测指标 | 预期稳健性标准 |
| :--- | :--- | :--- | :--- |
| **历史时间衰减 $\gamma$** | $\gamma \in \{0.50, 0.65, 0.80, 0.90\}$ | 回测 MAE / RMSE / 2028 Top 10 排名 | Top 10 名单稳定且 $\gamma=0.65$ 附近验证误差最优 |
| **训练时间窗口** | `1960–2024`, `1984–2024`, `1988–2024`, `1992–2024` | 2024 滚动回测 RMSE 与 PICP | 窗口变化下核心趋势一致，1988+ 兼顾样本与稳定 |
| **2028 赛程与参赛事态情景** | 基准(2024=329项) vs LA28增项情景 vs 俄罗斯/AIN回归情景 | 美/中/法/日等国预测增减及排名变化 | 显式给出情景区间，体现东道主选项目边际影响 |
| **名帅断点阈值** | 显著性 $Z_{\text{thresh}} \in \{1.8, 2.0, 2.5\}$ + 安慰剂检验 | 检出事件数与 $\hat{\delta}_{\text{coach}}$ 估计稳定性 | $\hat{\delta}_{\text{coach}}$ 方向稳健为正且 95% CI 不包含 0 |
| **零奖牌校准对比** | 未校准 LR vs Platt 校准 LR vs 泊松-二项 DP vs MC 10万次 | Brier Score、期待破零国数与 Odds 偏差 | DP 与 MC 误差 $<0.01$，校准后 Brier 更低 |

---

## 8. 代码实现任务清单

严格遵循 `2analysis-modeling` 阶段契约，下一阶段（`3coding-visual`）将依次实现以下脚本与产出：

| 任务 | 输入 | 输出 | 方法 | 校验 |
| :--- | :--- | :--- | :--- | :--- |
| **数据清洗与统一面板 (`code/preprocess.py`)** | `data/raw/*.csv`（5个原始文件） | `data/processed/panel_country_year.parquet` / `.csv`、`panel_country_sport_year.csv`、`clean_programs.csv`、`clean_hosts.csv` | 清除 `\xa0`、`cp1252` 读取、剔除 1906/停办、2024 逗号项目拆分与跨代 `Sport` 映射、团体 `(Year,NOC,Sport,Event,Medal)` 去重 | 清洗后 `medal_counts` NOC 数=164；2024 金牌守恒 $328+1=329$；0 缺失键 |
| **问题一 1A: 奖牌预测与 2028 榜单 (`code/problem1_medals.py`)** | `panel_country_year.csv`、`clean_programs.csv` | `results/p1_backtest_metrics.csv`、`results/p1_2028_projections.csv`、`results/p1_movers_2024_2028.csv`、`figures/fig1_*.pdf`~`fig3_*.pdf` | 指数衰减/规模/三阶段东道主特征 + NB-GLM & Ridge & GBRT SLSQP 凸集成 + 全球守恒校准 + 异方差 Bootstrap & Conformal PI | Expanding-Window 回测 2012–2024；$\hat{T} \ge \hat{G} \ge 0$；95% PICP $\in [0.90,0.98]$；守恒误差 $<10^{-6}$ |
| **问题一 1B: 零奖牌国家破零预测 (`code/problem1_first_medal.py`)** | `panel_country_year.csv`、2024 零奖牌 66 国列表 | `results/p1_first_medal_probs.csv`、`results/p1_first_medal_pmf.csv`、`figures/fig4_first_medal_distribution.pdf` | 离散时间 L2 逻辑回归 + 时间折 Platt 校准 + Poisson-Binomial DP 精确 PMF 与 Odds 计算 | 剔除 `AIN/EOR` 等非主权国；$10^5$ 次 MC 核验 DP 均值与方差偏差 $<10^{-3}$ |
| **问题一 1C: SDE 结构与东道主选项目 (`code/problem1_events.py`)** | `panel_country_sport_year.csv`、`clean_programs.csv`、`clean_hosts.csv` | `results/p1_event_fe_regression.csv`、`results/p1_country_sport_rca.csv`、`results/p1_host_lifecycle.csv`、`figures/fig5_*.pdf`、`fig6_*.pdf` | 双向固定效应对数回归（聚类稳健标准误）+ RCA / HHI 指标 + 2020/2024 新增项目增量统计 | 验证 $\beta_1, \beta_2, \beta_3$ 方向与 $p$ 值；各代表团 $\sum_s w_{c,s} = 1$ |
| **问题二: 名帅效应识别与三国推荐 (`code/problem2_coach.py`)** | `panel_country_sport_year.csv`、`panel_country_year.csv` | `results/p2_coach_breakpoints.csv`、`results/p2_scm_case_studies.csv`、`results/p2_did_summary.csv`、`results/p2_three_countries_rec.csv`、`figures/fig7_*.pdf`、`fig8_*.pdf` | 去混杂残差 $Z$ 断点检测 + SCM（SLSQP）+ Staggered DID + 郎平/卡罗利双真值验证 + 安慰剂检验 + 三梯队 $\text{CIOS}_{c,s}$ 评分 | 郎平/卡罗利案例显式检验；安慰剂 $p$ 值计算；推荐项目排除已饱和满额项目 |
| **问题三: 原创洞见与战略决策 (`code/problem3_insights.py`)** | 前序处理面板与 `results/p1_*`, `results/p2_*` | `results/p3_hhi_vulnerability.csv`、`results/p3_gender_efficiency.csv`、`figures/fig9_strategic_insights_matrix.pdf` | HHI–$V_c$ 四象限聚类、LRR 遗产保留率分解、女性夺牌效率 $\text{FME}_c$ 与 Spearman 相关性检验 | 数值 100% 追溯至中间计算表；给出统计检验 $p$ 值与 NOC 分层策略表 |
| **灵敏度与稳健性综合检验 (`code/sensitivity.py`)** | 清洗面板与各模块可配置参数 | `results/sensitivity_summary.csv`、`reports/RESULTS_REPORT.md`、`figures/fig10_sensitivity_analysis.pdf` | 扰动 $\gamma$、训练窗口、LA28/俄罗斯情景与名帅阈值 $Z$，汇总对比表 | 所有情景均完整跑通无报错，验证核心榜单与结论方向稳定性 |
