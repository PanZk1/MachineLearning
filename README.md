# MachineLearning — 路网图在交通预测中的作用

本仓库包含以下工作：

| 文件夹 | 阶段 | 内容 |
|---|---|---|
| [`gomo_graph_value/`](gomo_graph_value/) | **当前主线**（2026-11-29 起，GO-MO 马德里） | “真实路网图对交通预测到底贡献什么”：代码、SLURM 启动器、汇总结果、真实有向图、论证包（thesis_package，含 PDF 和 Fig0–9） |
| [`legacy_metr_la_waveaudit/`](legacy_metr_la_waveaudit/) | 早期阶段（METR-LA，WaveAudit） | 图审计 / 修复的最初方案：脚本 01–23、图表、结果、报告 PDF、`paper/main.tex`。论证包中的 F3 等结论以它为对照 |
| [`cpiri_v4/`](cpiri_v4/) | V4 独立贡献（本分支） | CPiRi 关系与图结构融合、5 排序器不确定性、分批迭代修复；包含运行说明、冻结资源和既有结果。尚未与组员的梯度修复及边权优化方法融合 |

从 [`gomo_graph_value/README.md`](gomo_graph_value/README.md) 开始阅读。

运行 V4 请从 [`cpiri_v4/README.md`](cpiri_v4/README.md) 开始；原始交通数据不上传，需按说明在本地或计算环境中准备。
