# 真实路网图到底贡献了什么？——论证包

> GO-MO Madrid（城市，15 min）+ PEMS04/08（高速，5 min）· 状态截至 2026-12-02（所有计划内实验已跑完，含 STID 残差学习 U5）
> 所有图和表都由 `code/make_figures.py` 直接从 `results/` 下的原始结果生成，没有手抄的数字。
> 结果更新后重跑：`.venv/bin/python thesis_package/code/make_figures.py`，再用 `code/build_pdf.py` 重新生成 PDF。

---

## 1. 总论点（Thesis）

> **在常规采样（≥15 min）的传感器网络中，真实路网图的价值分成两部分：**
> **（1）对有历史数据的传感器做预测时，图的收益几乎全部可以被“节点身份”和“日历规律”替代；只要训练和部署用同一张图，图里的错误也几乎无害，只有训练和部署的图不一致时才会造成严重伤害；**
> **（2）对没有历史数据的传感器（新装或坏掉的），图是推断其变化形状的不可替代来源。**
> **同时，有方向的图无法从常规采样的交通数据中恢复（有可检验的理论判据），只能来自地图几何。**

英文版（用于论文标题和摘要）：
*The road graph is not a forecasting feature but a source of identity for the unobserved: for observed sensors its gain is almost entirely substitutable by a node embedding plus calendar structure, and graph errors only hurt when the deployed graph differs from the training graph; for never-observed sensors it is the most reliable carrier of temporal shape — and its direction cannot be recovered from coarse-grained data, only from map geometry.*

## 2. 逻辑框架

```
                         问题：真实路网图贡献了什么？
                                     │
        ┌────────────────────────────┼─────────────────────────────┐
        ▼                            ▼                             ▼
  C1 有历史的传感器              C2 图从哪里来                  C3 无历史的传感器
  图的收益≈节点身份              数据推不出方向，必须用地图      图不可替代（形状）
  ├ C1.1 图≈节点 ID（Fig1,2）    ├ C2.1 边是否存在：弱（Fig4a）     ├ C3.1 绝对水平推不出（Fig6a）
  ├ C1.2 收益在常规时段（Fig3）  ├ C2.2 方向：≈猜（Fig4b）          ├ C3.2 形状：路网邻居最好（Fig6b）
  ├ C1.3 图不一致时有害（Fig1b,5,8a）├ C2.3 地图几何 0.94（Fig4c）  └ C3.3 形状上邻居平均胜过学习模型
  └ C4 误差来源：日历+自身残差（Fig8b, 9）└ C2.4 理论判据与采样间隔（Fig7）
        │                            │                             │
        └──────────► 推论 ◄───────────┴──────────────► 推论 ◄────────┘
     预测：节点 ID + 日历残差即可，       图的用途：作为“无观测节点的身份
     不必修图（F1）                        来源”，从地图构建，而不是从数据学
```

**三条论点之间的关系：**
- **C1 → 为什么不修复图：** 图对预测的边际价值很小；图的错误只在“训练和部署的图不一致”时有害，在错误图上重训几乎完全恢复。所以提升预测的方式是“不硬依赖图”，而不是“修好图”。这和 F1（修复无收益）一致。
- **C2 → 图从哪里来：** 即使想修复也做不到。数据中的方向信号在常规采样下低于混杂底噪（C2 理论），图必须来自外部地图。
- **C1 + C2 → C3：** 图唯一不可被节点身份替代的地方，是没有身份、也就是没有历史数据的传感器。这时图的价值完全来自地图结构，所以 C2 决定了 C3 能否成立。

## 3. 证据状态总表

| 论点 | 关键数字 | 图 | 证据强度 | 待补 |
|---|---|---|---|---|
| C1.1 图≈节点 ID | Transformer（3 种子）：不用图 64.7，只加 ID **62.35**，只加图 **62.32**，图+ID 62.09。DCRNN 11 种配置：节点 ID 拿回总收益的 75–102%，图在 ID 之上只多降 0.1–16.8%。STID：GO-MO 只加 ID 64.8，图+ID 64.5，只加图 75.9 | Fig1a, Fig2 | 强（3 模型 × 3 数据集 × 4 采样间隔 × 3 种子；另有城市/高速子切片） | — |
| C1.2 收益在常规时段 | 总收益：常规时段 22–52%，非常规 −20% 到 +20%。扣除节点 ID 后：非常规时段多为负（GO-MO −5% 到 −9%），第 1 步 −8% 到 +1% | Fig3 | 强（11 种配置 × 3 种子） | — |
| C1.3 图与训练不一致时有害 | 冻结模型：错 20% 的图 Transformer 77–81（不用图 64.7）、DCRNN 123–196；真实匹配错误 111–180（真实图 71.2）。**在错误图上重训：71.3–72.0，与真实图 71.2 持平** | Fig1b, Fig5, Fig8a | 强 | — |
| C4 误差来自哪里 | 线性分解：按星期几 −39%，自身残差 −13% 到 −28%，邻居 ≈0。只学日历残差的 DCRNN：图相对无图 GO-MO −2.0%，PEMS04 +2.2%，PEMS08 +3.9%。残差版 STID：图在 ID 之上 −0.6% / −0.6% / +0.9%；残差学习只在 PEMS04 上带来新的最好成绩 15.68（原来 16.24），GO-MO（64.53 对 64.52）和 PEMS08（13.40 对 13.29）没有提升 | Fig8b, Fig9 | 强（2 模型 × 3 数据集 × 4 设置 × 3 种子） | — |
| C2.1 判断边是否存在：弱 | AUC 0.71，对比距离相当的非边 0.65；对比 2 跳非边 0.54–0.58，与采样间隔无关 | Fig4a | 中 | — |
| C2.2 判断方向：≈猜 | GO-MO 15 min 0.58，隔 8 跳时 0.52；边约 65 s，采样 900 s | Fig4b | 强（有物理解释） | — |
| C2.3 地图几何胜过数据 | 判断车道方向：右手规则 0.94，数据 0.64–0.68 | Fig4c | 中（161 个传感器） | — |
| C2.4 可辨识性判据 | PEMS04 5 min 0.785 → 15 min 0.58 → 30/60 min 0.44；判据 κτ/Δ > σ_null 预言临界采样间隔约 7 min（高速）、约 3 min（城市） | Fig7 | 强（3 数据集 × 4 采样间隔 + 合成实验） | — |
| C3.1 绝对水平推不出 | 所有方法原始 MAE 约 350，什么都不用约 358 | Fig6a | 强 | — |
| C3.2 形状：路网邻居最好 | 只比形状：路网邻居 **104.6**，直线 kNN 114.5，最好的学习模型 108.5。6 个 GO-MO 切片全部复现（路网邻居比 kNN 好 8–14）；PEMS04 复现，PEMS08 不复现 | Fig6 | 强（v2，3 种子；跨切片复现） | — |
| C3.3 学习模型不胜过路网邻居 | IGNNK 原始 311 优于路网邻居 334，但形状 111 差于 94；我们的 G2I 方法原始 304、形状 99.3，也没有超过 | — | 中（只在形状上成立） | — |

“只比形状”：对每个新传感器做一次仿射校准 a·p+b 后的 MAE，只衡量时间变化形状对不对，不衡量绝对水平。这是一个理想情况下的指标，见 `claims/C3_*.md`。

## 4. 目录

| 路径 | 内容 |
|---|---|
| `README.md` | 本文件：总论点、框架、证据总表 |
| `claims/C1_observed_sensors_graph_is_identity.md` | 分论点 C1：论证、数据、图、局限 |
| `claims/C1b_C4_real_errors_and_error_decomposition.md` | C1.3b 真实匹配错误（冻结与重训）；C4 预测误差来源分解与残差学习 |
| `claims/C2_graph_not_identifiable_from_data.md` | 分论点 C2 |
| `claims/C2_theory.md` | C2 的理论：衰减界、混杂不可辨识、可检验判据 |
| `claims/C3_unobserved_sensors_graph_irreplaceable.md` | 分论点 C3 |
| `claims/F_refuted_and_open.md` | 被证伪的假设、尚未定论的问题、威胁有效性的因素 |
| `defense/slides_guide.md` | 答辩 slides 逐页指导和问答准备 |
| `figures/fig1…fig9 .pdf/.png` | 论证图（PDF 为矢量，用于论文；PNG 用于幻灯片） |
| `figures/_status.json` | 每张图依赖的数据是否已经齐全 |
| `tables/*.csv` | 每张图对应的数据表（可放入附录或补充材料） |
| `code/make_figures.py` | 生成全部图表的唯一来源 |
| `code/build_pdf.py` | 把本目录的 Markdown 和图拼成 `thesis_package.pdf` |

## 5. 数据来源对照

| 图 | 实验脚本 | 结果文件 |
|---|---|---|
| Fig1 | `scripts/72_cpiri_graph.py` | `results/cpiri_graph/h1_c500_dense__*__rep__s{0,1,2}.json` |
| Fig2 | `scripts/82_resolution.py` | `results/resolution_v2/*.json`（不含 `_resid`、`err-*` 和子切片） |
| Fig3 | `scripts/84_scenario_eval.py` | `results/84_scenario_eval.json` |
| Fig4 | `scripts/90_dir_feasibility.py`、`91_dir_tiebreak.py` | `results/90_*.json`、`results/91_*.json` |
| Fig5 | `scripts/72` TARGET=recon + `75_recon_summary.py` | `results/75_recon_summary_h1_c500_dense.json` |
| Fig6 | `scripts/72` HOLDOUT + `78_newsensor_summary.py` | `results/78_newsensor_summary_h1_c500_dense.json` |
| Fig7 | `scripts/92_dir_resolution.py` | `results/92_dir_resolution.json` |
| Fig8 | `scripts/95_real_err_eval.py`；`82` GRAPH=err-* 与 RESID=1；汇总 `scripts/96_summary.py` | `results/95_real_err_eval.json`、`results/resolution_v2/*`、`results/96_summary.json` |
| Fig9 | `scripts/85_model_zoo.py` RESID=1（STID）；汇总 `scripts/99_stid_resid_summary.py` | `results/zoo/*__stid__*.json`、`results/99_stid_resid_summary.json` |
| 文中 | `scripts/85_model_zoo.py`、`79`、`86_kriging.py`、`88_g2i.py`/`89`、`94`、`97` | `results/zoo/`、`79_*.json`、`kriging/`、`89_g2i_summary.json`、`94_*.json`、`97_*.json` |
