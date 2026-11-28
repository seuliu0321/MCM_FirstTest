# 方案

要依次调用这些 skill，按照里面要求完成任务。

用户偏好：
- 排版引擎：LaTeX（`xelatex`，本机已安装 TeX Live 2026）
- 竞赛类型：MCM（2025 MCM Problem C: Models for Olympic Medal Tables）
- 论文语言：英文主论文（所有图表、格式、排版与最终修改均以英文版为目标，MCM 强制要求）+ 中文同步翻译版（仅作简单翻译，直接复用英文版图表，同样使用 `.tex` 编写）
- 子问题数量：已固化为 3 个顶层子问题（子问题一含 1A/1B/1C 三项耦合子任务，共 5 大建模模块，详见 `reports/ANALYSIS_MODELING_REPORT.md`）

workflow:
   step      skills
1. 赛题分析与建模设计 - `2analysis-modeling` -> `reports/ANALYSIS_MODELING_REPORT.md`
2. 编程实现和图表生成 - `3coding-visual` -> `code/`, `data/processed/`, `results/`, `figures/*.pdf`, `reports/RESULTS_REPORT.md`
3. 流程与架构图绘制 - `4drawio` -> `figures/*.drawio`, `figures/*.pdf`, `reports/DRAWIO_REPORT.md`
4. 竞赛论文撰写 - `5writing` -> `paper/en/main.tex`（英文主论文）+ `paper/en/sections/*.tex` + `paper/zh/main.tex`（中文翻译版）+ `paper/zh/sections/*.tex`（两版共用 `../../figures/*.pdf` 英文图表）
5. 验证和验收 - `6verity` -> `reports/VERIFY_REPORT.md`

---

## 项目目录结构

```text
MCM_FirstTest/
├── plan.md                             # 1: 本方案文件（1start-mathmodel）
├── todo.md                             # 1: 阶段性待办清单（1start-mathmodel）
├── README.md                           # 1: 仓库说明与编译指南
├── .gitignore                          # 1: Git 忽略规则（保留 *.pdf 与 data/raw/*.csv）
├── data/
│   ├── raw/                            # 1: 2025 MCM Problem C 官方 5 个原始 CSV 文件
│   └── processed/                      # 2: 清洗后国家-项目-年份统一面板与中间数据
├── reports/                            # 各阶段文档报告
│   ├── ANALYSIS_MODELING_REPORT.md     # 1: 赛题分析与建模报告（2analysis-modeling）
│   ├── RESULTS_REPORT.md               # 2: 实验结果与图表说明（3coding-visual）
│   ├── DRAWIO_REPORT.md                # 3: 非数据型图示说明（4drawio）
│   └── VERIFY_REPORT.md                # 5: 最终验收报告（6verity）
├── code/                               # 2: 可复现建模与可视化代码（3coding-visual）
├── results/                            # 2: 模型预测表、回测指标与导出结果（3coding-visual）
├── figures/                            # 2+3: 所有英文图表（两版论文共享）
│   ├── *.pdf                           #     数据图（3coding-visual）+ 流程/架构图（4drawio）
│   └── *.drawio                        #     非数据图源文件（4drawio）
└── paper/                              # 4: LaTeX 论文目录（5writing）
    ├── en/                             #     英文主论文（最终格式与修改目标）
    │   ├── main.tex
    │   └── sections/
    └── zh/                             #     中文翻译版（复用 ../../figures/*.pdf）
        ├── main.tex
        └── sections/
```

---

## 2025C 赛题建模总蓝图

围绕“国家-项目-年份”统一三维面板，以一条主线串联全部 5 个核心建模模块：

1. **模块 1 — 奖牌榜预测模型与 2028 洛杉矶预测**：为每个参赛国预测金牌数（Gold）与总奖牌数（Total），报告预测不确定性与精度（滚动时间验证 MAE/RMSE/R²、排序相关性、区间覆盖率），输出 2028 完整预测表及 95% 预测区间，并量化对比 2024 进步/退步代表团。
2. **模块 2 — 零奖牌国家“首枚奖牌”突破预测**：纳入历史从未夺牌的参赛 NOC（2024 参赛国中仍有 66 个零奖牌），预测 2028 首次夺牌国家数量及对应概率/赔率（Odds）估计，识别高潜力候选国。
3. **模块 3 — SDE 项目结构与东道主选项目效应**：严格遵循 IOC 的 Sport–Discipline–Event（SDE）层级，定量刻画设项数量/结构对各国奖牌产出的影响、各国核心优势项目（如贡献度、HHI、RCA）及成因，并剥离分析东道主自主增设/调整项目对奖牌榜的边际影响。
4. **模块 4 — “名帅效应”（Great Coach Effect）实证检测与 3 国投资量化**：在无显式教练字段下，通过残差突变/结构断点/准实验（DID、SCM）方法识别潜在名帅效应，利用郎平、Béla Károlyi 等历史案例作外部事实验证，量化平均奖牌增量，并挑选 3 个国家推荐具体投入项目及预期增量。
5. **模块 5 — 原创洞见与 NOC 战略启示**：提炼非显而易见的模型发现（如项目集中度抗风险、东道主周期规律、性别红利或中小国破零路径），转化为面向国家奥委会（NOC）的可执行决策建议。

---

## 约束与风险控制

### 硬性比赛约束
1. **严格数据边界**：模型训练与定量分析 **必须且只能** 使用 `data/raw/` 中官方提供的 5 个数据集；外部资料仅可用于背景说明、案例核查与结果解释，并须完整标注参考文献。
2. **篇幅控制**：英文主论文 PDF 总页数 **不超过 25 页**（含 1 页 Summary Sheet、Table of Contents、正文与 References）；AI Use Report 附于文末且 **不计入** 25 页上限。
3. **数据假设透明**：题面明确指出名称变更与记录异常的处理属于建模过程本身，所有清洗、映射与历史国名承继规则必须在论文中明确定义并作敏感性分析。
4. **数值与图表溯源**：论文正文所有数值、区间与结论必须严格来源于 `reports/RESULTS_REPORT.md`、`results/` 与 `figures/`，严禁编造或手改指标。

### 实测数据陷阱与清洗预案
1. **隐藏空白符（`\xa0`）**：`summerOly_medal_counts.csv` 中有 49 个 NOC 名称含尾部不可见空格（如 `'United States\xa0'`），读取时须统一标准化空白字符。
2. **赛程表年份与编码问题**：`summerOly_programs.csv` 并非纯 UTF-8（需 `latin1`/`cp1252` 读取），实际数据仅至 `2024`（无 `2028` 列），含 `1906*` 届间运动会、`•` 表演项目符号及底部 3 行汇总行，须清洗并对 2028 赛程明确基准假设与情景检验。
3. **团体项目重复计牌**：`summerOly_athletes.csv` 按运动员逐人记录，团体项目会导致同一奖牌出现多条记录，需按 `(Year, NOC, Sport, Event, Medal)` 合理去重并与 `summerOly_medal_counts.csv` 校验对齐。
4. **国家口径与历史政权更迭**：`athletes` 表的 `Team` 含 `Germany-1`、`Denmark/Sweden` 等细分或联合队名，且跨表存在英文全称与 3 字母 `NOC` 映射及苏联/独联体/ROC、东西德、南斯拉夫等历史拆分问题，须建立统一 `NOC` 主键映射表与明确继承规则。
5. **东道主文本清洗与停办年份**：`summerOly_hosts.csv` 含 `\xa0`、1916/1940/1944 三届停办记录及 2020 东京延期说明文本，须正则解析国家并剔除停办届次。
6. **早期与现代奥运异质性**：1896–1924 年间参赛规模、项目体系与现代差异极大（且含冷战抵制年份 1980/1984），须通过时代划分、时间衰减权重或时期虚拟变量控制结构性偏移。

---

## 阶段边界约定

- `3coding-visual` 负责生成所有依赖计算结果或实验输出的数据图表（PDF），统一输出至 `figures/`。
- `4drawio` 只负责概念图、算法流程图、模型架构图、技术路线图等非数据型图示（`.drawio` 源码 + 导出 `.pdf`），不重复绘制统计图。
- `5writing` 负责决定图表在论文中的布局与章节插入（英文主论文与中文翻译版共用 `../../figures/*.pdf`），并负责使用 `xelatex` 编译验证（跑两遍以解决交叉引用），严禁编造数值结论。
