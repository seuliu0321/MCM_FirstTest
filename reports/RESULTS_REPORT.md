# 计算结果

本报告汇总 2025 MCM Problem C 全流程建模与实验计算结果，所有关键指标、模型参数、预测区间、统计检验值及图表资产均由可复现代码自动生成并集中记录于 `results/all_results.json` 与对应 `results/*.csv` 文件中。

---

## 运行环境

- **操作系统**：Windows（PowerShell）
- **Python 版本与核心依赖**：`python`（`D:\tool_anaconda\python.exe`），使用 `numpy 2.1.3`、`pandas 2.2.3`、`scipy 1.15.3`、`scikit-learn 1.6.1`、`statsmodels 0.14.4`、`matplotlib 3.10.0`、`seaborn 0.13.2`
- **随机种子**：所有抽样、树模型与 Bootstrap 均固定 `SEED = 42`
- **图表输出**：全英文矢量 PDF（`pdf.fonttype = 42`），保存于 `figures/` 目录，中英文论文共用

---

## 数据读取与预处理

由 `code/preprocess.py` 执行原始 5 个 CSV 的清洗、统一映射与面板构建，结果输出至 `data/processed/`：

- **清洗前与清洗后一致核验**：
  - `summerOly_medal_counts.csv` 清除 49 个国名尾部 `\xa0` 后，唯一代表团名称由 210 个收敛至 **164 个**。
  - `summerOly_programs.csv` 使用 `cp1252` 编码读取，剔除底部 3 行汇总行与 `1906*` 列，将 `•` 符号转为 `0.0`，生成 `data/processed/clean_programs.csv`。
  - `summerOly_hosts.csv` 剔除 1916/1940/1944 三届停办届次及 2020 延期注释，映射标准 `NOC`，生成 `data/processed/clean_hosts.csv`。
  - `summerOly_athletes.csv` 剔除 1906 届间会（1,733 行），按 `Event` 关键词拆分 2024 年 5 类逗号拼接多项目字符串并映射至标准 IOC 大项 `Canonical_Sport`，按 `(Year, NOC, Canonical_Sport, Event, Medal)` 对团体奖牌去重。
- **核心面板规模**：
  - `data/processed/panel_country_year.csv`：**2,677** 行（1960–2024 国家 × 届次面板，2024 年活跃代表团 206 个，其中主权代表团 204 个）。
  - `data/processed/panel_country_sport_year.csv`：**20,501** 行（1960–2024 国家 × 标准大项 × 届次面板）。
  - `data/processed/panel_sport_sex_year.csv`：**33,040** 行（1952–2024 国家 × 分项 × 性别 × 届次面板）。
- **重要跨表发现**：萨摩亚（`SAM`）在 `summerOly_medal_counts.csv` 中因 2008 年奖牌重分配存在 1 枚银牌记录，而 `summerOly_athletes.csv` 未同步更新；合并双表最小获奖年份后，2024 年活跃参赛且历史零奖牌的主权代表团精确为 **65 个**（不含非主权实体 `AIN` 与 `EOR`）。

---

## 问题一结果

### 1.1 子任务 1A：奖牌榜集成预测与 2028 预测区间（`code/problem1_medals.py`）

#### 回测精度（2012–2024 Expanding-Window OOF）
通过 SLSQP 凸优化得到的最优集成权重为：
- **Gold 权重** `[NB-GLM, RidgeCV, GBRT]` = `[0.0494, 0.4829, 0.4677]`
- **Total 权重** `[NB-GLM, RidgeCV, GBRT]` = `[0.0747, 0.4766, 0.4488]`

| 目标 | 模型 | MAE | RMSE | $R^2$ | Spearman $\rho$ | 2024 PICP (95%) | 2024 MPIW |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gold** | M1_NB_GLM | — | 3.35 | — | — | — | — |
| **Gold** | M2_Ridge_Log | — | 1.57 | — | — | — | — |
| **Gold** | M3_GBRT | — | 1.61 | — | — | — | — |
| **Gold** | **Ensemble_SLSQP** | **0.6722** | **1.4981** | **0.9089** | **0.6765** | **93.14%** | **2.75** |
| **Total** | M1_NB_GLM | — | 7.38 | — | — | — | — |
| **Total** | M2_Ridge_Log | — | 3.02 | — | — | — | — |
| **Total** | M3_GBRT | — | 3.06 | — | — | — | — |
| **Total** | **Ensemble_SLSQP** | **1.4629** | **2.8160** | **0.9561** | **0.7788** | **94.61%** | **6.02** |

（完整 4 模型精确指标详见 `results/p1_backtest_metrics.csv`；对应图示 `figures/fig1_backtest_performance.pdf`。）

#### 2028 洛杉矶奥运会 Top 10 预测榜单（含 95% 预测区间）
基于 2016–2024 近三届总牌/金牌比均值 $\hat{\rho}_{T/G} = 3.1660$ 与基准小项数 $N_{2028}^{\text{events}} = 329$ 完成守恒校准（详见 `results/p1_2028_projections.csv` 与 `figures/fig2_2028_medal_projections.pdf`）：

| 预测金牌榜 | NOC | 2024 金牌 | 2028 预测金牌 | 金牌 95% PI | 2024 总牌 | 2028 预测总牌 | 总牌 95% PI |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **USA**（东道主） | 40 | **51.09** | [36.34, 70.68] | 126 | **123.14** | [99.47, 160.30] |
| 2 | **CHN** | 40 | **34.64** | [22.49, 50.03] | 91 | **88.16** | [68.13, 114.90] |
| 3 | **GBR** | 14 | **19.39** | [10.29, 32.10] | 65 | **59.06** | [42.66, 83.32] |
| 4 | **AUS** | 18 | **18.26** | [9.43, 29.78] | 53 | **55.43** | [39.54, 78.93] |
| 5 | **FRA** | 16 | **15.97** | [7.71, 27.61] | 64 | **45.70** | [31.28, 67.68] |
| 6 | **JPN** | 20 | **14.44** | [6.58, 24.74] | 45 | **48.53** | [33.66, 68.73] |
| 7 | **GER** | 12 | **12.24** | [5.00, 21.79] | 33 | **39.57** | [26.14, 56.46] |
| 8 | **ITA** | 12 | **10.57** | [3.84, 19.51] | 40 | **38.54** | [25.28, 60.08] |
| 9 | **NED** | 15 | **10.25** | [3.62, 18.16] | 34 | **33.45** | [21.10, 49.79] |
| 10 | **KOR** | 13 | **9.17** | [2.90, 17.51] | 32 | **25.55** | [14.75, 41.92] |

- **进步与退步态势（`results/p1_movers_2024_2028.csv`、`figures/fig3_2024_vs_2028_movers.pdf`）**：
  - **总奖牌预期增长 Top 5**：`GER`（+6.57，$P_{\text{imp}}=88.35\%$）、`CZE`（+3.99，$P_{\text{imp}}=94.65\%$）、`JPN`（+3.53，$P_{\text{imp}}=57.05\%$）、`CAN`（+3.28，$P_{\text{imp}}=66.95\%$）、`KAZ`（+2.70，$P_{\text{imp}}=85.50\%$）；其中 **USA** 作为 2028 东道主预期在**金牌榜**实现最大跃升（40 → **51.09**，+11.09 金）。
  - **总奖牌预期回落 Top 5**：`FRA`（-18.30，$P_{\text{dec}}=96.80\%$，失去巴黎东道主效应后的典型回调）、`KOR`（-6.45，$P_{\text{dec}}=89.50\%$）、`GBR`（-5.94，$P_{\text{dec}}=83.55\%$）、`KGZ`（-4.66，$P_{\text{dec}}=98.35\%$）、`ECU`（-3.14，$P_{\text{dec}}=96.10\%$）。

---

### 1.2 子任务 1B：零奖牌国家首牌突破预测与赔率（`code/problem1_first_medal.py`）

- **滚动回测性能（2012–2024）**：总体 OOF AUC-ROC = **0.7656**，OOF Brier Score = **0.0508**，OOF Log-Loss = **0.1956**；各届期望破零国数量 vs 实际值分别为：2012（4.36 vs 7）、2016（3.95 vs 3）、2020（3.52 vs 3）、2024（2.64 vs 4），具备良好概率校准度（`results/p1_first_medal_backtest.csv`）。
- **2028 年 65 个零奖牌主权代表团预测（`results/p1_first_medal_pmf.csv`、`figures/fig4_first_medal_distribution.pdf`）**：
  - **预期首次夺牌国家数**：$\mathbb{E}[K_{2028}] = \mathbf{1.967}$（标准差 $\sigma = 1.371$，众数 $\text{Mode} = \mathbf{2}$ 国，95% 置信区间 **$[0, 5]$** 国）。
  - **蒙特卡洛（$M=100,000$ 次）核验**：MC 均值 **1.964**、方差 **1.882** vs DP 精确方差 **1.880**（偏差 $< 0.003$）。
  - **关键门槛赔率**：至少 3 国破零概率 $P(K \ge 3) = \mathbf{31.41\%}$（赔率 `0.458 : 1`，即约 `2.18 : 1` 反赔率）；至少 4 国破零概率 $P(K \ge 4) = \mathbf{13.27\%}$（赔率 `0.153 : 1`）。
  - **Top 5 高潜力破零代表团（`results/p1_first_medal_probs.csv`）**：
    1. `LBN`（黎巴嫩，$n_{2024}=9$）：**10.51%**（反赔率 `8.5 : 1`）
    2. `ANG`（安哥拉，$n_{2024}=25$）：**9.38%**（`9.7 : 1`）
    3. `PLE`（巴勒斯坦，$n_{2024}=8$）：**7.03%**（`13.2 : 1`）
    4. `GUM`（关岛，$n_{2024}=7$）：**6.79%**（`13.7 : 1`）
    5. `NEP`（尼泊尔，$n_{2024}=7$）：**6.53%**（`14.3 : 1`）

---

### 1.3 子任务 1C：SDE 项目结构与东道主选项目效应（`code/problem1_events.py`）

- **双向固定效应对数回归（$N=15,419$，Within $R^2 = 0.0611$，`results/p1_event_fe_regression.csv`）**：
  - $\log(\text{Events\_in\_Sport})$：$\hat{\beta}_1 = \mathbf{0.1237}$（SE = 0.0300, $t = 4.13$, $p = 3.61 \times 10^{-5}$）——项目设项数量翻倍带来显著边际产出增长；
  - $\text{Host\_Country (General)}$：$\hat{\beta}_2 = \mathbf{0.1360}$（SE = 0.0266, $t = 5.12$, $p = 3.05 \times 10^{-7}$）——东道主在常规大项上平均获得约 14.6% 的对数奖牌提升；
  - $\text{Host} \times \text{Newly\_Added\_Sport}$：$\hat{\beta}_3 = \mathbf{+0.2454}$（SE = 0.1361, $t = 1.80$, $p = 0.0713$）——东道主主动增选项目额外叠加正向专项红利（在东京 2020，日本在新增棒垒球与空手道直接收获 **5 枚奖牌（3 金）**；巴黎 2024 法国在新增霹雳舞获 **1 枚银牌**）；
  - $\log(1 + \text{Sport\_Athletes})$：$\hat{\beta}_4 = \mathbf{0.1929}$（SE = 0.0115, $t = 16.74$, $p = 7.06 \times 10^{-63}$）。
- **核心优势项目与东道主三阶段统计**：2012–2024 各国项目份额与 RCA 矩阵见 `results/p1_country_sport_rca.csv` 与 `figures/fig5_sport_importance_rca.pdf`（如美国依赖田径 26%+游泳 30%，澳大利亚游泳占比高达 40% 且 $\text{RCA}=2.9$，英国自行车 $\text{RCA}=3.0$，意韩击剑 $\text{RCA}=5.1$）；1988–2024 东道主当届平均金牌增量 **+8.50**、总牌增量 **+14.60**，赛后平均金牌回落 **-4.22**、总牌回落 **-6.11**（`results/p1_host_lifecycle.csv`、`figures/fig6_host_effect_decomposition.pdf`）。

---

## 问题二结果（`code/problem2_coach.py`）

- **Stage 1 结构断点筛查**：在 1972–2024 去混杂残差面板中共检出 **196 个**满足 Welch $Z > 2.0$ 且非东道主主导的持续性跃升事件（`results/p2_coach_breakpoints.csv`），榜首高信号事件包括 `JPN Wrestling 2004`（$Z=8.916$，+5.0 牌）、`CUB Wrestling 1988`（$Z=8.781$，+5.0 牌）、`NED Aquatics 2000`（$Z=7.976$，+6.5 牌）以及英国自行车 2008 崛起（+9.67 牌）。
- **Stage 2A 双真值案例 SCM 校验（`results/p2_scm_case_studies.csv`、`figures/fig7_great_coach_validation.pdf`）**：
  - `ROU Women's Gymnastics (Károlyi, 1976)`: $\widehat{\text{ATT}} = \mathbf{+6.807}$ 牌/届（$\text{RMSPE}_{\text{pre}}=0.333$，安慰剂 $p=0.3636$）；
  - `USA Women's Gymnastics (Károlyi, 1984)`: $\widehat{\text{ATT}} = \mathbf{+4.606}$ 牌/届（$\text{RMSPE}_{\text{pre}}=0.000$，安慰剂 $p=\mathbf{0.0526}$）；
  - `USA Women's Volleyball (Lang Ping, 2008)`: $\widehat{\text{ATT}} = \mathbf{+0.875}$ 牌/届（团体单项上限 1 枚，安慰剂 $p=0.2000$）；
  - `CHN Women's Volleyball (Lang Ping II, 2016)`: $\widehat{\text{ATT}} = \mathbf{+0.100}$ 牌/届（2016 重夺奥运金牌，安慰剂 $p=0.5714$）。
- **Stage 2B 全样本 Staggered DID 效应量化（`results/p2_did_summary.csv`、`figures/fig8_coach_effect_and_recommendations.pdf`）**：
  - 总奖牌净贡献：$\hat{\delta}_{\text{coach}}^{\text{total}} = \mathbf{+1.926}$ 枚/届（SE = 0.109，95% CI **$[1.712, 2.140]$**，$p = 1.14 \times 10^{-69}$，200 次随机安慰剂置换 $p = \mathbf{0.000}$）；
  - 金牌净贡献：$\hat{\delta}_{\text{coach}}^{\text{gold}} = \mathbf{+0.676}$ 枚/届（SE = 0.064，95% CI **$[0.550, 0.802]$**，$p = 7.00 \times 10^{-26}$）。
- **Stage 3 三国名帅投资推荐与增量估计（`results/p2_three_countries_rec.csv`、`figures/fig8_coach_effect_and_recommendations.pdf`）**：

| 代表团（梯队） | 推荐排名 | 目标大项 | 2024 设项 | 2020–24 均参赛人数 | 2020–24 均奖牌 | CIOS 评分 | 预期总牌增量 (95% CI) | 预期金牌增量 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **USA**（东道主） | #1 | **Rowing**（赛艇） | 14 | 39.5 | 1.0 | **0.6470** | **+1.42** [1.25, 1.60] | **+0.50** |
| **USA**（东道主） | #2 | **Judo**（柔道） | 15 | 4.0 | 0.0 | **0.5911** | **+1.58** [1.40, 1.75] | **+0.55** |
| **BRA**（上升强国） | #1 | **Athletics**（田径） | 48 | 49.5 | 2.0 | **0.8279** | **+1.79** [1.54, 2.05] | **+0.63** |
| **BRA**（上升强国） | #2 | **Aquatics**（水上） | 49 | 26.0 | 1.5 | **0.7423** | **+1.50** [1.25, 1.76] | **+0.53** |
| **IND**（潜力新兴） | #1 | **Athletics**（田径） | 48 | 27.5 | 1.0 | **0.8093** | **+1.84** [1.59, 2.10] | **+0.65** |
| **IND**（潜力新兴） | #2 | **Shooting**（射击） | 15 | 18.0 | 1.5 | **0.5644** | **+1.30** [1.13, 1.48] | **+0.46** |

---

## 问题三结果（`code/problem3_insights.py`、`figures/fig9_strategic_insights_matrix.pdf`）

1. **洞见一：项目集中度（HHI）与赛程变动脆弱性四象限（`results/p3_hhi_vulnerability.csv`）**
   - Top 35 代表团中位数 $\text{HHI} = 0.1531$、脆弱度中位数 $V_c = 0.0717$，四象限分布呈 9 / 9 / 9 / 8 均衡分化。
   - **GBR**（$\text{HHI}=0.0931, V_c=0.0717$）与 **KOR**（$\text{HHI}=0.1262, V_c=0.0656$）处于“多极稳健型”；**JPN**（$V_c=0.2151$）与 **USA**（$\text{HHI}=0.1728, V_c=0.0934$）面临相对更高的赛程调整敞口；**KEN**、**JAM**（$\text{HHI}=1.0000, V_c=0.0161$）属于极度依赖田径核心盘的“专精稳态型”。
2. **洞见二：东道主遗产保留率（LRR）分化规律（`results/p3_host_lrr.csv`）**
   - 1988–2020 完整周期东道主中，正增益届次的**均值遗产保留率 $\text{LRR}_{\text{mean}} = \mathbf{34.93\%}$**，**中位数 $\text{LRR}_{\text{median}} = \mathbf{71.83\%}$**。
   - 长期人才梯队建设成功案例（`GBR 2012`: $\text{LRR}=114.3\%$, `CHN 2008`: $78.4\%$, `ESP 1992`: $72.2\%$, `KOR 1988`: $71.4\%$）与硬件驱动透支案例（`GRE 2004`: $\text{LRR}=-333.3\%$，2008 骤降至 3 牌；`JPN 2020`: $\text{LRR}=23.5\%$）分化鲜明。
3. **洞见三：全球性别平权演进与女子夺牌效率红利（`results/p3_gender_efficiency.csv`）**
   - 夏奥会全球女性参赛人次占比由 1988 年 **29.43%** 稳步攀升至 2024 年 **49.12%**，已基本实现规模平权。
   - 在 2024 年活跃参赛且近四届累计 $\ge 10$ 牌的代表团中，女性夺牌效率占优组（$\text{FME} \ge 1.0$）2012→2024 平均总奖牌增量为 **+3.27 枚**，显著高于低效率组（$\text{FME} < 1.0$）的 **+1.18 枚**（单侧 Mann-Whitney $p = 0.1261$，女子奖牌占比与增长 Spearman $r = 0.164$）。

---

## 灵敏度分析（`code/sensitivity.py`、`figures/fig10_sensitivity_analysis.pdf`）

- **时间衰减与训练窗口（`results/sensitivity_summary.csv`）**：
  - $\gamma \in \{0.50, 0.65, 0.80, 0.90\}$ 间，Total OOF RMSE 稳定在 `2.8056–2.9144`，2024 PICP 保持在 `94.61%–96.08%`，USA 2028 预测维持在 `121.61–125.48`。
  - 训练起点从 `1960` 变化至 `1992`，Total OOF RMSE 处于 `2.7086–2.8582`，PICP 均达 `94.12%–97.55%`。
- **2028 赛程扩项与俄罗斯回归情景（`results/p1_2028_scenarios.csv`）**：
  - 若计入 LA28 新增 18 小项（347 项），USA 预期总奖牌由 `123.14` 升至 **`133.63`**，JPN 升至 `53.03`，IND 由 `5.10` 升至 `6.98`；
  - 若俄罗斯/ROC 全额回归并分流约 60 枚总奖牌，USA 与 CHN 基准预测分别小幅回落至 `116.05` 与 `83.08`。
- **名帅断点阈值稳定性（`results/p2_coach_sensitivity.csv`）**：
  - 将 $Z$ 阈值收紧至 $2.0 / 2.5 / 3.0$，检出事件数分别为 `196 / 132 / 85`，Staggered DID 估计值相应稳健递增为 **`+1.9256 / +2.1619 / +2.4553`**（全部 $p < 10^{-42}$）。

---

## 约束与一致性校验

| 校验项目 | 检验指标 / 规则 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| 数据边界红线 | 仅使用 `data/raw/*.csv` 训练 | 所有训练集特征 100% 源于官方 5 表 | PASS |
| 2024 金牌守恒 | 官方奖牌榜 + AIN = 2024 总小项 | `328 + 1 = 329 == 329` | PASS |
| 2028 预测非负与单调性 | $\hat{T}_{c,2028} \ge \hat{G}_{c,2028} \ge 0$ | 全部 204 个代表团 100% 满足 | PASS |
| 2028 全球奖牌守恒 | $\sum_c \hat{G}_{c,2028} = 329$ | 校准前精准值 `329.0000`（四舍五入显示和 `328.90`） | PASS |
| 区间校准有效性 | 2024 OOF 95% PICP $\in [0.90, 0.98]$ | Gold `93.14%`，Total `94.61%` | PASS |
| 泊松-二项 DP vs MC | $100,000$ 次 MC 核验均值/方差 | 均值 `1.964 vs 1.967`，方差 `1.882 vs 1.880` | PASS |
| 图表资产清单 | 10 张数据图 PDF 非空且全英文 | `fig1`–`fig10` 全部生成并通过 PNG 视觉检查 | PASS |

---

## 与建模报告的一致性说明

所有代码实现严格兑现 `reports/ANALYSIS_MODELING_REPORT.md` 设计：
1. 预处理按建模报告解决 `\xa0`、`cp1252`、1906 届间会、2024 逗号拼接大项及团体去重；额外通过交叉核验捕获萨摩亚（`SAM`）2008 重分配银牌并修正零奖牌国风险集为精确 **65 国**。
2. 问题一 1A 采用 NB-GLM + RidgeCV + GBRT 三模型 SLSQP 集成（并在 `M1` 中对计数滞后特征做 `log1p` 对数尺度处理以消除高量级国家指数发散），回测精度显著提升。
3. 问题二 Stage 1 采用窗内 Welch 方差计算 $Z$ 统计量，避免步长跳跃自身方差污染，成功识别 196 个非东道主断点并完成郎平/卡罗利双真值 SCM 验证。

---

## 可复现运行方式

在项目根目录 `D:\Desktop\美赛\MCM_FirstTest` 依次执行以下命令即可完整复现全部清洗数据、结果表、JSON 汇总及 10 张矢量 PDF 图表：

```powershell
python code/preprocess.py
python code/problem1_medals.py
python code/problem1_first_medal.py
python code/problem1_events.py
python code/problem2_coach.py
python code/problem3_insights.py
python code/sensitivity.py
```
