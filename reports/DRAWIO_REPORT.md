# 架构与流程示意图生成报告（Pure-Vector TikZ Upgrade）

## 图示清单（`figures/`）

| 文件 | 源码 | 类型 | 嵌入位置 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `figures/fig_roadmap.pdf` | `code/diagrams/fig_roadmap.tex` | 总体技术路线全景图（TikZ + `fontawesome5`） | 第 1 节（Our Work） | 已编译并通过视觉核验 |
| `figures/fig_flow_q1.pdf` | `code/diagrams/fig_flow_q1.tex` | 问题一三轨耦合机理图（1A / 1B / 1C） | 第 3.1 节 | 已编译并通过视觉核验 |
| `figures/fig_flow_q2.pdf` | `code/diagrams/fig_flow_q2.tex` | 问题二去混杂残差与双重因果检验机理图（含内嵌阶跃示意） | 第 3.2 节 | 已编译并通过视觉核验 |
| `figures/fig_noc_playbook.pdf` | `code/diagrams/fig_noc_playbook.tex` | 四维奥委会战略行动矩阵（Executive NOC Playbook） | 第 7 节（结论） | 已编译并通过视觉核验 |

---

## 升级说明

- **由 DrawIO 矩形框升级为纯矢量 LaTeX TikZ 机理图**：采用 `standalone` + `xelatex` + `fontawesome5` 编译生成无损嵌入式矢量 PDF，统一采用论文标准色板（Navy `#1B365D`、Teal `#2A9D8F`、Amber `#D99216`、Crimson `#C84B31`、Plum `#6D597A`）与低饱和莫兰迪底色，彻底清除原始代码标识符，以数学符号、虚线分组容器、校准回流弧与内嵌阶跃小图增强视觉叙事力。
- **旧版 DrawIO 文件保留说明**：`figures/fig_roadmap.drawio`、`figures/fig_flow_q1.drawio`、`figures/fig_flow_q2.drawio` 作为历史源备份保留于目录中，正文引用全部指向升级后的无损矢量 PDF。
