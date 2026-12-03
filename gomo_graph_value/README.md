# GO-MO：真实路网图对交通预测的贡献

- **论点与证据**：[`thesis_package/README.md`](thesis_package/README.md)（C1/C2/C3/C4、被证伪的假设 F），PDF 见 `thesis_package/thesis_package.pdf`
- **代码地图**：[`CODE_MAP.md`](CODE_MAP.md)——每一步用哪个脚本、结果写到哪里（原项目根目录 README）
- **进度报告**：`report/progress_report_2026-12-01.pdf`

## 本文件夹包含

| 路径 | 内容 |
|---|---|
| `scripts/` | 全部实验代码（`NN_*.py` 为步骤脚本，其余为共享模块，如 `stdata.py`、`dcrnn.py`） |
| `slurm/` | SLURM 启动器 |
| `results/` | 所有指标 JSON/CSV（不含模型权重）。`resolution_v2/` 为有效版本，v1 已作废未上传 |
| `graphs/slice_*/` | 四个论文用切片的真实有向图：`W_true.npy`（邻接矩阵）、`graph.npz`、`meta.json`、`validation.json` |
| `thesis_package/` | 论证包：claims、figures、tables、答辩指导、`code/make_figures.py`、`code/build_pdf.py` |
| `report/` | 12-01 进度报告及生成脚本 |
| `logs_jobids/` | SLURM 作业编号表，用于追溯每个结果来自哪次运行 |
| `ext_patches/` | 对外部官方代码的改动（AGCRN `Run.py` 一行补丁） |

## 未上传（体积大或可再生成）

- `data/`：GO-MO 原始数据和切片中的 `flow.npy` / `occ.npy` / Sundial 缓存（约 8.5 GB）；PEMS04/08 原始数据。用 `30 → 31 → 33` 脚本重建。
- `results/**/*.pt`：模型权重（约 3.5 GB）。
- `ext/`：外部官方仓库，按原地址克隆即可——CPiRi（JasonStraka/CPiRi @3f1e00f）、AGCRN（LeiBAI/AGCRN @7fbbf2a，再应用 `ext_patches/`）、IGNNK（Kaimaoge/IGNNK @09fbcee）、INCREASE（zhengchuanpan/INCREASE @f0f5a88）。
- `.venv`、SLURM 日志、scratch、对话记录、任务书。

路径说明：脚本默认在项目根目录运行（`PYTHONPATH=scripts`），`CODE_MAP.md` 中的 `data/`、`ext/` 路径指本地完整工程。
