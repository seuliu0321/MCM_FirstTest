# 架构与流程示意图生成报告（Pure-Vector TikZ Upgrade — PODIUM Framework）

## 图示清单（`figures/`）

| 文件 | 源码 | 类型 | 嵌入位置 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `figures/fig_roadmap.pdf` | `code/diagrams/fig_roadmap.tex` | PODIUM 耦合建模技术路线图（含闭环名帅反馈弧 `Closed-Loop Coach Shock`） | 第 1.2 节 | 已编译并通过 `--strict` 核验 |
| `figures/fig_flow_q1.pdf` | `code/diagrams/fig_flow_q1.tex` | 问题一三轨耦合机理图（1A / 1B / 1C） | 第 3.1 节 | 已编译并通过 `--strict` 核验 |
| `figures/fig_flow_q2.pdf` | `code/diagrams/fig_flow_q2.tex` | 问题二去混杂残差与多重因果检验机理图（含内嵌阶跃示意） | 第 3.2 节 | 已编译并通过 `--strict` 核验 |
| `figures/fig_noc_playbook.pdf` | `code/diagrams/fig_noc_playbook.tex` | 含纯矢量微缩国旗的四维奥委会战略行动矩阵（Executive NOC Playbook） | 第 7.2 节 | 已编译并通过 `--strict` 核验 |

---

## 升级说明

- **PODIUM 闭环架构品牌化**：`fig_roadmap.tex` 在三柱容器上方拓展顶部留白，添加从 Problem 2（Causal Coaches）回馈至 Problem 1（Predictive Ensemble）的红色虚线闭环反馈弧（`Coach Shock (-0.102 RMSE)`），并更新消融实验、Hurdle/Share 对比与 IPW-DID 检验证明标签。
- **纯矢量无损微缩国旗徽章**：`fig_noc_playbook.tex` 通过 `\AtBeginDocument` 外部 `\savebox` 预编译 6 枚纯 TikZ 矢量微缩国旗（GBR、KOR、GRE、USA、BRA、IND），彻底避免嵌套 `tikzpicture` 样式泄漏与 `worldflags` 默认宽高溢出，在 4 张 KPI 徽章内实现印刷级图文混排对齐。
- **旧版 DrawIO 文件保留说明**：`figures/fig_roadmap.drawio`、`figures/fig_flow_q1.drawio`、`figures/fig_flow_q2.drawio` 作为历史源备份保留于目录中，正文引用全部指向升级后的无损矢量 PDF。
