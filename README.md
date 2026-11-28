# MCM_FirstTest — 2025 MCM Problem C: Models for Olympic Medal Tables

本仓库为 **2025 年美国大学生数学建模竞赛（MCM）C 题** 全流程建模与双语论文工作区，遵循 `1start-mathmodel` 工作流规范组织。

## 目录结构

- `plan.md` / `todo.md`：整体项目规划、约束控制与阶段待办清单
- `data/raw/`：官方提供的 5 个原始 CSV 数据集（`summerOly_medal_counts.csv`、`summerOly_athletes.csv`、`summerOly_hosts.csv`、`summerOly_programs.csv`、`data_dictionary.csv`）
- `data/processed/`：清洗与标准化后的建模中间数据
- `code/`：可复现的数据清洗、建模求解、回测验证与绘图脚本
- `results/`：模型预测结果、误差评估与导出指标表
- `figures/`：所有论文图表（英文标注 PDF 矢量图及 `.drawio` 源文件，中英文论文共用）
- `reports/`：各阶段沉淀文档（分析建模报告、结果报告、图示说明、验收报告）
- `paper/en/`：英文主论文（LaTeX 源码，所有格式与图表调整以此版本为最终标准）
- `paper/zh/`：中文翻译版（LaTeX 源码，仅作对应中文翻译，直接引用 `../../figures/*.pdf`）

## 论文编译说明（LaTeX / XeLaTeX）

项目采用 `xelatex` 编译（需连续运行两遍以确保目录与交叉引用正确解析）：

```bash
# 英文主论文
cd paper/en && xelatex main.tex && xelatex main.tex

# 中文翻译版
cd paper/zh && xelatex main.tex && xelatex main.tex
```
