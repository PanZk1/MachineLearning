# 真实路网图对交通预测的贡献：代码地图

> 2026-12-02 整理。论点、证据和图表见 `thesis_package/README.md`；本文件只讲**代码怎么组织、每一步用哪个脚本、结果写到哪里**。

## 1. 目录

| 路径 | 内容 |
|---|---|
| `scripts/` | 全部实验代码。`NN_*.py` 是可直接运行的实验脚本，编号就是步骤号；不带编号的是被多个脚本共享的模块 |
| `scripts/_archive/` | 历史备份（`.bak*`）和已被合并的旧模块。不再被调用，只留作对照 |
| `slurm/` | SLURM 启动器，一个实验脚本对应一个 `.sh`，用法写在每个文件的第 8–9 行 |
| `data/gomo/` | GO-MO 原始数据、地图匹配结果和切片 `slice_TAG/`（主切片是 `slice_h1_c500_dense`） |
| `data/pems_raw/astgcn/` | PEMS04 / PEMS08（ASTGCN 发布版） |
| `ext/` | 外部官方代码：CPiRi（含 STID 模块）、AGCRN、IGNNK、INCREASE |
| `results/` | 实验结果。JSON 存指标，`.pt` 存模型。`results/resolution/` 是**作废**的 v1（定时采样衰减有 bug），请用 `resolution_v2/` |
| `logs/` | SLURM 日志和作业编号表（`*_jobids.txt`） |
| `thesis_package/` | 论证包：论点、Fig0–9、数据表、答辩指导、PDF。`code/make_figures.py` 只读 `results/` |
| `report/` | 12-01 进度报告（PDF 和生成脚本） |
| `scratch/` | 计算节点可见的临时区。`pylib/` 放 reportlab（生成 PDF 用），`pre_refactor/` 是 12-02 重构前的脚本快照 |
| `tutor.txt`、`conversation*.md` | 最初的任务书；Mac 时期的完整对话记录 |

## 2. 共享模块（`scripts/`，不带编号）

| 模块 | 作用 | 使用者 |
|---|---|---|
| `stdata.py` | **预测实验的统一数据协议**：读 PEMS04/08 和 GO-MO 切片；聚合到采样间隔 DT（同一块内非缺失值取均值）；按时间先后划分；12 步输入 → 12 步输出的窗口；日历时段均值曲线（残差学习和按工况分层都用它） | 82、84、85、95 |
| `dcrnn.py` | DCRNN（Li 等 2018）的 PyTorch 实现，忠实于官方 TF 版；可选节点 ID 嵌入（`emb_dim`） | 40、41、71、72、82、84、85、95 |
| `gomo_common.py` | OSM 路网（RNG）读成有向边数组、传感器表、文本规范化 | 31、33、88、91、93、gomo_audit |
| `gomo_graph.py` | 真实有向图的构建：在 OSM 主干路网上做“首次命中”收缩 | 33、91、93 |
| `gomo_corrupt.py` | 图损坏规格字符串（`del:P:SEED`、`adddist:…` 等） | 40、41、61、71、72、gomo_audit |
| `gomo_calendar.py` | GO-MO 日历特征（`FEAT=tod|cal`） | 40、41、71、72、88 |
| `gomo_audit.py` | 无标签的图审计与修复（HistGB，交叉拟合） | 71、72 |

**改数据协议时只改 `stdata.py`。** 改完运行 `.venv/bin/python scripts/check_stdata.py`。它把新代码和 `scratch/pre_refactor/` 里重构前的内联代码逐位对比，覆盖所有数据集和采样间隔。

## 3. 实验流水线（按论证顺序）

运行方式：`sbatch -J NAME slurm/<launcher>.sh ARGS`；CPU 任务用 `slurm/9x_cpu.sh`（会排除 node7，那台机器文件读写会卡住）。
所有脚本都用 `.venv/bin/python`，并设置 `PYTHONPATH=scripts`（启动器已经设好）。

### 3.0 数据和真实图（GO-MO）
| 脚本 | 做什么 | 输出 | 启动器 |
|---|---|---|---|
| `30_gomo_ingest.py` | 年度 CSV 转成 Parquet，并统计每个传感器每月的数据质量 | `data/gomo/traffic_2024.parquet`、`results/30_quality_2024.npz` | `30_ingest.sh` |
| `31_gomo_match.py` | 学一个“传感器 → 有向路段”的匹配器，只用几何和元数据，不用交通数据 | `data/gomo/match.npz`、`results/31_match_report.json` | — |
| `33_gomo_slice.py` | 选传感器、构建真实图、截取时间段、验证 | `data/gomo/slice_TAG/`（`flow.npy`、`graph.npz`、`meta.json`） | `33_slice_main.sh` 等 |

### 3.1 最初的计划：审计并修复图（已被证伪，F1/F3）
| 脚本 | 做什么 | 输出 |
|---|---|---|
| `40_train_dcrnn.py`、`41_frozen_eval.py` | 在切片上训练 DCRNN；冻结后换上损坏的图测试 | `results/dcrnn/`、`results/frozen_*.json` |
| `50_wave_events.py` | LWR 交通波事件能否判断方向（F3） | `results/50_wave_*.json` |
| `60_cpiri_train.py`、`61_cpiri_attention.py` | CPiRi 端到端训练；它的注意力和真实图对比 | `results/cpiri/`、`results/61_attn_*.json` |
| `70_sundial_cache.py` | 缓存 Sundial 隐状态（72 要用） | `slice_TAG/sundial_*.npy` |
| `71_audit_eval.py` | 闭环：损坏 → 审计 → 修复 → 冻结的 DCRNN（F1：修复器从不改动图） | `results/audit/` |

### 3.2 C1：对有历史数据的传感器，图 ≈ 节点身份
| 脚本 | 做什么 | 输出 | 图 |
|---|---|---|---|
| `72_cpiri_graph.py` | 带图结构编码的 Transformer（基于缓存的 Sundial），做图、ID、增强的消融 | `results/cpiri_graph/` | Fig1 |
| `82_resolution.py` | DCRNN：不用图 / 只加 ID / 只加图 / 图 + ID × 采样间隔；`GRAPH=err-*` 在真实匹配错误图上重训；`RESID=1` 只学日历残差 | `results/resolution_v2/` | Fig2、Fig8 |
| `83_resolution_summary.py` | 82 的图收益汇总 | `results/83_resolution_summary_v2.json` | — |
| `84_scenario_eval.py` | 82 模型的结果按场景分层（工况、时段、预测步长、节点度） | `results/84_scenario_eval.json` | Fig3 |
| `85_model_zoo.py` | GWNet / STID × 4 种图设置；`RESID=1` 只学残差 | `results/zoo/` | 正文、Fig9 |

### 3.3 坏传感器复原（F4）
| 脚本 | 做什么 | 输出 | 图 |
|---|---|---|---|
| `72_cpiri_graph.py TARGET=recon` | 复原被遮住的传感器（`slurm/73_recon.sh`） | `results/cpiri_graph/` | Fig5 |
| `74_recon_baselines.py`、`75_recon_summary.py` | 不用学习的基线；汇总 | `results/75_recon_summary_*.json` | Fig5 |
| `76_error_strata.py` | 图在几何有歧义的地方是否更有用（F2：不是） | `results/76_error_strata_*.json` | — |

### 3.4 C3：没有历史数据的新传感器
| 脚本 | 做什么 | 输出 | 图 |
|---|---|---|---|
| `72_cpiri_graph.py HOLDOUT=0.2` | 归纳式新传感器测试（`slurm/77_newsensor.sh`） | `results/cpiri_graph/` | Fig6 |
| `78_newsensor_summary.py` | 汇总，并和基线比较 | `results/78_newsensor_summary_*.json` | Fig6 |
| `79_newsensor_replicate.py` | 在 6 个 GO-MO 切片和 PEMS 上复现 | `results/79_newsensor_replicate.json` | — |
| `86_kriging.py` | IGNNK / INCREASE（最先进的克里金方法） | `results/kriging/` | — |
| `88_g2i.py`、`89_g2i_summary.py` | 我们提出的 G2I 方法（F8：没有通过门槛） | `results/g2i/`、`results/89_g2i_summary.json` | — |

### 3.5 C2：有向图不能从数据中恢复
| 脚本 | 做什么 | 输出 | 图 |
|---|---|---|---|
| `90_dir_feasibility.py` | 只用数据判断边是否存在、方向如何 | `results/90_dir_feasibility_*.json` | Fig4 |
| `91_dir_tiebreak.py` | 交通数据能否帮助匹配器在双向道路上定方向 | `results/91_dir_tiebreak_*.json` | Fig4c |
| `92_dir_resolution.py` | 判断方向的能力随采样间隔怎么变（PEMS 5–60 min） | `results/92_dir_resolution.json` | Fig7 |
| `94_dir_synthetic.py` | 用合成数据检验衰减界（C2 理论） | `results/94_dir_synthetic.json` | — |

### 3.6 C1.3b / C4：真实匹配错误，误差来源
| 脚本 | 做什么 | 输出 | 图 |
|---|---|---|---|
| `93_real_errors.py` | 按真实匹配流程的失败方式生成错误图 | `slice_h1_c500_dense/W_err_*.npy`、`results/93_real_errors.json` | — |
| `95_real_err_eval.py` | 冻结的 DCRNN 换上真实错误图测试 | `results/95_real_err_eval.json` | Fig8a |
| `96_summary.py` | 82 在错误图上重训、82 残差版的汇总 | `results/96_summary.json` | Fig8 |
| `97_residual_decomp.py` | 用线性模型逐级分解误差（日历 → 自身残差 → 邻居） | `results/97_residual_decomp_*.json` | — |
| `99_stid_resid_summary.py` | STID 残差版对比普通 STID 和残差版 DCRNN | `results/99_stid_resid_summary.json` | Fig9 |

### 3.7 其他
| 脚本 | 做什么 | 输出 |
|---|---|---|
| `80_agcrn_missing.py` | AGCRN 官方代码在 PEMS 上的复现（含缺失数据设置） | `results/agcrn/` |
| `check_stdata.py` | `stdata.py` 的回归检查 | 只在屏幕上打印 |

## 4. 被比较的模型

| 模型 | 简介 | 代码 |
|---|---|---|
| DCRNN | 扩散图卷积放进 GRU 编码器-解码器；必须有图（没有图时退化为每个节点共享的 GRU） | `scripts/dcrnn.py` |
| GWNet | 扩张门控时间卷积 + 图卷积 + 可学习的自适应邻接矩阵 | `85_model_zoo.py` 中的 `GWNet` |
| STID | 不用图、不用循环网络：过去 12 步 + 节点嵌入 + 时段嵌入 + 星期嵌入，经残差 MLP 直接输出 12 步。“只加图”版本去掉节点嵌入，在每层 MLP 后加一次路网消息传递 | `85_model_zoo.py` 中的 `STIDG`；MLP 模块来自 `ext/CPiRi/baselines/STID` |
| 图 Transformer | 冻结 Sundial 编码每个传感器，用不带位置编码的通道 Transformer 加图结构偏置 | `72_cpiri_graph.py` |
| AGCRN、IGNNK、INCREASE | 官方代码 | `ext/` |

## 5. 复现性说明

- 主实验都用 3 个种子（0/1/2）。DCRNN 和 STID 在同一 GPU 型号上可以**逐位复现**（12-02 已验证）。GWNet 不行：卷积用了非确定性的 cuDNN 算法，同一脚本同一种子跑两次，结果差约 1%。所以 GWNet 只看 3 个种子的均值。
- 所有 z-score 统计量、日历曲线和 HA 都只用训练段的数据。
- 结果更新后重新生成论证包：`.venv/bin/python thesis_package/code/make_figures.py`，然后 `PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_pdf.py`。
