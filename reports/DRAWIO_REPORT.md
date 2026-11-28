# DrawIO 图示生成报告

## 图示清单

| 文件 | 类型 | 来源依据 | 用途 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `figures/fig_roadmap.drawio` / `figures/fig_roadmap.pdf` | 总体技术路线图 | `reports/ANALYSIS_MODELING_REPORT.md` 第 1 节 | 展示从官方 5 表清洗、三大子问题耦合到灵敏度验证的整体解题架构 | 已生成并通过视觉检查 |
| `figures/fig_flow_q1.drawio` / `figures/fig_flow_q1.pdf` | 问题一求解流程图 | `reports/ANALYSIS_MODELING_REPORT.md` 第 4 节（1A/1B/1C） | 并行展示 1A 集成+Conformal、1B 泊松-二项 DP 与 1C 双向固定效应流水线 | 已生成并通过视觉检查 |
| `figures/fig_flow_q2.drawio` / `figures/fig_flow_q2.pdf` | 问题二求解流程图 | `reports/ANALYSIS_MODELING_REPORT.md` 第 5 节（Stage 1–3） | 展示去混杂残差 $Z$ 筛查、SCM/Staggered DID 验证及 CIOS 三国投资决策流 | 已生成并通过视觉检查 |

---

## 未生成图示及原因

- `fig_flow_q3`（问题三单独流程图）：问题三为基于问题一与问题二产出的三项定量战略洞见分析（HHI-脆弱度矩阵、LRR 遗产保留率、FME 性别效率），逻辑已完整纳入总体技术路线图 `fig_roadmap.pdf` 及数据图 `fig9_strategic_insights_matrix.pdf`，无需为凑数量单独绘制流程图。
- `fig_pipeline`（独立数据清洗图）：数据清洗步骤已在 `fig_roadmap.pdf` 顶部专设流程模块清晰概括，避免与路线图内容重复。

---

## 导出与自检记录

- **导出工具说明**：本机环境未安装桌面版 `draw.io` CLI（`draw.io`/`drawio`/`inkscape` 命令均不存在）。为保证论文可立即使用无损矢量图，编写了 XML 解析渲染脚本 `code/render_drawio_pdf.py`，直接读取 `.drawio` 源码中的 `<mxGraphModel>` 节点坐标、颜色、字号与连接边，输出嵌入式字体（`pdf.fonttype = 42`）矢量 PDF。
- **视觉自检与修复过程**：
  - 使用 `pdftoppm -png -r 140` 导出全部 3 张 PDF 为 PNG 进行逐图审阅；
  - 首轮检查发现 `fig_flow_q1` 三列矩形框间存在轻微文字溢出、以及 `fig_roadmap` 底部框文字贴边；
  - 随即在 `figures/fig_flow_q1.drawio` 将画布宽扩至 `1360` 并加宽列框，同时在 `code/render_drawio_pdf.py` 将文字缩放比由 `0.85` 调整为 `0.76` 后重新导出；
  - 二次导出 PNG 复检确认 3 张非数据图均无文字溢出、无节点重叠、箭头连接清晰、全英文标注且色彩风格与数据图完全统一；检查完毕后已清理临时预览目录 `_tmp/`。

---

## 给论文阶段的嵌入建议

1. `figures/fig_roadmap.pdf`：嵌入 **Section 1 Introduction（Our Approach）**，建议英文 caption：`Overall modeling roadmap linking IOC data preprocessing, medal projections, causal coach-effect inference, and strategic NOC insights.`（中文版同步译注）。
2. `figures/fig_flow_q1.pdf`：嵌入 **Section 3 Model Design and Methodology（Problem 1）**，建议英文 caption：`Coupled methodological pipeline for Problem 1: ensemble medal forecasting (1A), Poisson-Binomial first-medal odds (1B), and two-way fixed-effects SDE attribution (1C).`
3. `figures/fig_flow_q2.pdf`：嵌入 **Section 3 Model Design and Methodology（Problem 2）**，建议英文 caption：`Three-stage causal identification and CIOS recommendation workflow for estimating the great coach effect.`
