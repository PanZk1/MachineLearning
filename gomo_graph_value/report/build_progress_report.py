"""Progress report + code guide (Chinese) -> report/progress_report_2026-12-01.pdf
All result numbers in tables/figures are read from results/ at build time (no hand-copied numbers), except where the
text says "memory/log" (older runs whose summary is quoted from earlier analysis).
Usage: PYTHONPATH=<dir with reportlab> .venv/bin/python report/build_progress_report.py"""
import os, re, json, glob, html, collections, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether, Preformatted, CondPageBreak)

P = '/home/pzhou27/project/ML_task'; R = f'{P}/results'; OUT = f'{P}/report'; os.makedirs(f'{OUT}/fig', exist_ok=True)
PDF = f'{OUT}/progress_report_2026-12-01.pdf'
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
LATF = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
pdfmetrics.registerFont(TTFont('CJK', FONT)); pdfmetrics.registerFont(TTFont('LAT', LATF)); pdfmetrics.registerFont(TTFont('MONO', MONO))
for b in (0, 1):
    for i in (0, 1): addMapping('CJK', b, i, 'CJK')
CJK_CMAP = set(FT2Font(FONT).get_charmap())
font_manager.fontManager.addfont(FONT); font_manager.fontManager.addfont(LATF)
plt.rcParams['font.family'] = ['DejaVu Sans', 'Droid Sans Fallback']


def latwrap(m):  # Droid Sans Fallback lacks Latin glyphs -> set those runs in DejaVu Sans
    out = []
    for part in re.split(r'(<[^>]+>)', m):
        if part.startswith('<'): out.append(part); continue
        toks = re.findall(r'&[a-z]+;|&#\d+;|.', part, flags=re.S); buf, lat = '', None
        for t in toks:
            l = t.startswith('&') or ord(t) not in CJK_CMAP
            if lat is not None and l != lat: out.append(f'<font name="LAT">{buf}</font>' if lat else buf); buf = ''
            buf += t; lat = l
        if buf: out.append(f'<font name="LAT">{buf}</font>' if lat else buf)
    return ''.join(out)


INK, INK2, ACC, RULE, SOFT = (colors.HexColor(c) for c in ('#191919', '#555555', '#1757ac', '#cccccc', '#f3f6fa'))
ST = dict(
    title=ParagraphStyle('t', fontName='CJK', fontSize=21, leading=30, textColor=INK, alignment=TA_CENTER, spaceAfter=8),
    sub=ParagraphStyle('s', fontName='CJK', fontSize=10.5, leading=16, textColor=INK2, alignment=TA_CENTER),
    h1=ParagraphStyle('h1', fontName='CJK', fontSize=15, leading=21, textColor=ACC, spaceBefore=4, spaceAfter=7, wordWrap='CJK'),
    h2=ParagraphStyle('h2', fontName='CJK', fontSize=12, leading=17, textColor=INK, spaceBefore=9, spaceAfter=4, wordWrap='CJK'),
    h3=ParagraphStyle('h3', fontName='CJK', fontSize=10.3, leading=15, textColor=ACC, spaceBefore=6, spaceAfter=2, wordWrap='CJK'),
    body=ParagraphStyle('b', fontName='CJK', fontSize=9.1, leading=14.3, textColor=INK, spaceAfter=4, wordWrap='CJK'),
    quote=ParagraphStyle('q', fontName='CJK', fontSize=9.3, leading=14.8, textColor=INK, leftIndent=6, borderPadding=6,
                         backColor=SOFT, spaceBefore=4, spaceAfter=8, wordWrap='CJK'),
    bullet=ParagraphStyle('bl', fontName='CJK', bulletFontName='LAT', fontSize=9.1, leading=14.3, textColor=INK, leftIndent=13,
                          bulletIndent=3, spaceAfter=2, wordWrap='CJK'),
    cell=ParagraphStyle('c', fontName='CJK', fontSize=7.5, leading=10.3, textColor=INK, wordWrap='CJK'),
    cellh=ParagraphStyle('ch', fontName='CJK', fontSize=7.7, leading=10.3, textColor=colors.white, wordWrap='CJK'),
    cap=ParagraphStyle('cap', fontName='CJK', fontSize=8.2, leading=12.5, textColor=INK2, spaceAfter=6, wordWrap='CJK'),
    code=ParagraphStyle('code', fontName='MONO', fontSize=6.9, leading=8.9, textColor=INK, backColor=colors.HexColor('#f6f6f6'),
                        borderPadding=4, leftIndent=4, spaceBefore=3, spaceAfter=7),
)
W = A4[0] - 34 * mm
story = []


def para(t, s='body'): story.append(Paragraph(latwrap(t), ST[s]))
def h1(t): story.append(CondPageBreak(60 * mm)); para(t, 'h1')
def h2(t): story.append(CondPageBreak(30 * mm)); para(t, 'h2')
def h3(t): para(t, 'h3')
def bl(items):
    for t in items: story.append(Paragraph(latwrap(t), ST['bullet'], bulletText='•'))
def quote(t): para(t, 'quote')
def code(t): story.append(Preformatted(t.strip('\n'), ST['code']))
def fig(path, cap, w=W):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize(); story.append(KeepTogether([Image(path, w, w * ih / iw), Paragraph(latwrap(cap), ST['cap'])]))


def table(rows, cw=None, hl=None):
    """rows[0] = header. cw = relative column widths. hl = set of row indices to shade."""
    data = [[Paragraph(latwrap(str(c)), ST['cellh' if r == 0 else 'cell']) for c in row] for r, row in enumerate(rows)]
    cw = cw or [1] * len(rows[0]); tot = sum(cw)
    t = Table(data, colWidths=[W * c / tot for c in cw], repeatRows=1)
    sty = [('BACKGROUND', (0, 0), (-1, 0), ACC), ('GRID', (0, 0), (-1, -1), 0.3, RULE), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
           ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3), ('TOPPADDING', (0, 0), (-1, -1), 2),
           ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]
    for r in (hl or []): sty.append(('BACKGROUND', (0, r), (-1, r), SOFT))
    t.setStyle(TableStyle(sty)); story.append(t); story.append(Spacer(1, 6))


# ============================== load results ==============================
def mean_by(dirn, keyf, metric='MAE_all'):
    D = collections.defaultdict(list)
    for f in glob.glob(f'{R}/{dirn}/*.json'):
        d = json.load(open(f))
        if isinstance(d.get('test'), dict) and metric in d['test']: D[keyf(d)].append(d['test'][metric])
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in D.items()}


RES = mean_by('resolution_v2', lambda d: (d['ds'], d['dt'], d['graph'] + ('_resid' if d.get('resid') else '')))  # keep RESID=1 runs apart
ZOO = mean_by('zoo', lambda d: (d['ds'], d['dt'], d['model'], d['graph']))
KR = {}  # kriging: one result per (ds, model, rel, split), latest file wins (smoke duplicates of split 0 exist)
for f in sorted(glob.glob(f'{R}/kriging/*.json'), key=os.path.getmtime):
    d = json.load(open(f)); KR[(d['ds'], d['model'], d['rel'], d['split'])] = d['test']
KRA = collections.defaultdict(list)
for (ds, m, rel, h), t in KR.items(): KRA[(ds, m, rel)].append((t['raw'], t['shape'], t['corr']))
NS79 = json.load(open(f'{R}/79_newsensor_replicate.json'))
SC84 = json.load(open(f'{R}/84_scenario_eval.json'))
f = lambda x, n=1: f'{x:.{n}f}'
def r(k): return RES.get(k, (np.nan, 0, 0))
def share(ds, dt):  # fraction of the identity->true gain recovered by node id alone; and graph beyond id
    i, n, t, tn = (r((ds, dt, g))[0] for g in ('identity', 'nid', 'true', 'true_nid'))
    return (i - n) / (i - t), (n - tn) / n

# ============================== figures ==============================
C = dict(identity='#b9b9b9', nid='#e08a2c', true='#1757ac', true_nid='#2a9d6f', none='#b9b9b9')
LAB = dict(identity='无图无ID', nid='只加节点ID', true='只加路网图', true_nid='图+ID', none='无图无ID')


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.3)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3)
    boxes = [
        (0.1, 3.2, 'GO-MO 原始 CSV\n+ OSM 路网 pkl', '#eeeeee'), (2.1, 3.2, '30 ingest\n→ parquet + 质量表', '#dfe9f7'),
        (4.1, 3.2, '31 match\n传感器→有向路段 (GBDT)', '#dfe9f7'), (6.1, 3.2, '33 slice\n选点 + 真实有向图', '#dfe9f7'),
        (8.1, 3.2, 'slice_TAG/\nflow.npy graph.npz', '#fff3d6'),
        (0.1, 1.6, 'C1 预测：图≈节点ID?\n40/41, 72, 82, 84, 85', '#e3f3ea'), (2.6, 1.6, 'C2 图能从数据推出吗?\n50, 61, 90, 91, 92', '#e3f3ea'),
        (5.1, 1.6, 'C3 无历史传感器\n72 HOLDOUT, 74–79, 86', '#e3f3ea'), (7.6, 1.6, 'F 被证伪路线\n71 audit/repair, 76', '#f6e1e1'),
        (2.1, 0.1, '汇总: 75, 78, 83, 84 → results/*.json', '#eeeeee'), (5.6, 0.1, 'thesis_package/code/make_figures.py\n→ Fig1–6 + 本报告', '#eeeeee'),
    ]
    for x, y, t, c in boxes:
        w = 2.3 if y < 1 or y > 3 else 2.2; w = 3.2 if y < 1 else (1.8 if y > 3 else 2.3)
        ax.add_patch(plt.Rectangle((x, y), w, 0.95, fc=c, ec='#777', lw=.8)); ax.text(x + w / 2, y + .47, t, ha='center', va='center', fontsize=8.3)
    for x0, x1 in [(1.9, 2.1), (3.9, 4.1), (5.9, 6.1), (7.9, 8.1)]: ax.annotate('', (x1, 3.67), (x0, 3.67), arrowprops=dict(arrowstyle='->', lw=1))
    for x in [1.25, 3.75, 6.25, 8.75]: ax.annotate('', (x, 2.55), (9.0, 3.2), arrowprops=dict(arrowstyle='->', lw=.7, color='#888'))
    for x in [1.25, 3.75, 6.25]: ax.annotate('', (min(x, 6.5) if x < 5 else 7.2, 1.05), (x, 1.6), arrowprops=dict(arrowstyle='->', lw=.7, color='#888'))
    ax.text(0.1, 2.85, '共享库: gomo_common · gomo_graph · gomo_corrupt · gomo_calendar · gomo_audit · dcrnn', fontsize=8, color='#555')
    fig.tight_layout(); p = f'{OUT}/fig/pipeline.png'; fig.savefig(p, dpi=200); plt.close(fig); return p


def fig_c1():
    sets = [('gomo', 15, 'GO-MO 15min'), ('gomo', 60, 'GO-MO 60min'), ('PEMS04', 15, 'PEMS04 15min'), ('PEMS04', 30, 'PEMS04 30min'),
            ('PEMS08', 15, 'PEMS08 15min'), ('PEMS08', 30, 'PEMS08 30min')]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[3, 2]))
    ax = axs[0]; G = ['identity', 'nid', 'true', 'true_nid']; x = np.arange(len(sets))
    for k, g in enumerate(G):
        v = [r((d, t, g))[0] / r((d, t, 'identity'))[0] for d, t, _ in sets]; e = [r((d, t, g))[1] / r((d, t, 'identity'))[0] for d, t, _ in sets]
        ax.bar(x + (k - 1.5) * .2, v, .2, yerr=e, color=C[g], label=LAB[g], capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels([s[2] for s in sets], fontsize=7.5); ax.set_ylim(.4, 1.05); ax.set_ylabel('MAE / 无图MAE', fontsize=8)
    ax.set_title('DCRNN（82, 3 种子）', fontsize=9); ax.legend(fontsize=7, ncol=4, loc='upper center'); ax.tick_params(labelsize=7)
    ax = axs[1]; zs = [('gomo', 15, 'stid', 'GO-MO STID'), ('gomo', 15, 'gwnet', 'GO-MO GWNet'), ('PEMS04', 15, 'stid', 'P04 STID'), ('PEMS08', 15, 'stid', 'P08 STID')]
    x = np.arange(len(zs))
    for k, g in enumerate(['none', 'nid', 'true', 'true_nid']):
        v = [ZOO.get((d, t, m, g), (np.nan,))[0] / ZOO[(d, t, m, 'none')][0] for d, t, m, _ in zs]
        ax.bar(x + (k - 1.5) * .2, v, .2, color=C[g], label=LAB[g])
    ax.set_xticks(x); ax.set_xticklabels([z[3] for z in zs], fontsize=7.5); ax.set_ylim(.4, 1.05); ax.set_title('其他架构（85）', fontsize=9); ax.tick_params(labelsize=7)
    fig.tight_layout(); p = f'{OUT}/fig/c1.png'; fig.savefig(p, dpi=200); plt.close(fig); return p


def fig_c3():
    rows = [('nbr_graph', NS79['h1_c500_dense|15']['res']['nbr_graph']), ('knn_euclid', NS79['h1_c500_dense|15']['res']['knn_euclid']),
            ('knn_match', NS79['h1_c500_dense|15']['res']['knn_match']), ('global_tow', NS79['h1_c500_dense|15']['res'].get('global_tow'))]
    names, raw, shp = [], [], []
    for n, d in rows:
        if d: names.append(n.replace('_', '\n')); raw.append(d['raw'][0]); shp.append(d['shape'][0])
    for (ds, m, rel), v in sorted(KRA.items()):
        if ds == 'gomo': a = np.array(v).mean(0); names.append(f'{m.upper()}\n{rel}\nn={len(v)}'); raw.append(a[0]); shp.append(a[1])
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4)); x = np.arange(len(names))
    cols = ['#2a9d6f' if n.startswith('nbr') else ('#1757ac' if n[:3] in ('IGN', 'INC') else '#b9b9b9') for n in names]
    for ax, v, t in [(axs[0], raw, '原始 MAE（含绝对水平）'), (axs[1], shp, '只比形状 MAE（逐传感器仿射校准后）')]:
        ax.bar(x, v, color=cols); ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6.2, linespacing=.9); ax.set_title(t, fontsize=9); ax.tick_params(labelsize=7)
        for i, y in enumerate(v): ax.text(i, y, f'{y:.0f}', ha='center', va='bottom', fontsize=6.5)
    fig.suptitle('GO-MO 从未观测的 20% 传感器：当前状态估计（79 非学习 10 划分 / 86 学习 SOTA, 同一划分 rng）', fontsize=9)
    fig.tight_layout(); p = f'{OUT}/fig/c3.png'; fig.savefig(p, dpi=200); plt.close(fig); return p


FP, F1, F3 = fig_pipeline(), fig_c1(), fig_c3()

# ============================== content ==============================
story += [Spacer(1, 30 * mm)]
para('真实路网图到底贡献了什么？', 'title')
para('项目进展、下一步计划与代码体系说明', 'sub'); story.append(Spacer(1, 4)); para('GO-MO Madrid（城市, 15 min）+ PEMS04/08（高速, 5 min） · 状态截至 2026-12-01', 'sub')
story.append(Spacer(1, 12 * mm))
quote('<b>一句话：</b>对有历史数据的传感器，路网图带来的预测收益约 90% 可被一个可学习的“节点身份”向量替代，且图错了比没图更差；'
      '有向路网无法从 15 分钟交通数据中恢复，只能来自地图几何；而对从未观测过的传感器（新装/坏掉），路网邻居是推断其时间变化“形状”的最好来源——'
      '简单的路网邻居平均在形状上胜过所有学习模型，包括 IGNNK / INCREASE 两个 kriging SOTA。')
para('<b>本报告结构：</b>§1 项目怎么走到现在；§2 进展总表（完成/运行中/未完成）；§3 结论与关键数字（全部从 results/ 读取）；'
     '§4 下一步（按优先级）；§5 代码体系（分层、每个文件做什么、哪些是核心、哪些可归档）；§6 核心代码精讲；§7 复现命令；§8 已知问题与风险。')
story.append(PageBreak())

# ---------------- §1
h1('1　项目演变：从“修图”到“图到底有什么用”')
table([['阶段', '时间', '做了什么', '为什么转向'],
       ['P0 原提案', '10 月', 'CPiRi 注意力诊断并修复 METR-LA 传感器图的错边（tutor.txt）', 'METR-LA 的图是距离核伪图，没有真实路网可对照'],
       ['P1 换数据', '11-29', 'GO-MO Madrid：OSM 路网 + 学习式传感器地图匹配 + first-hit 收缩 → 真实有向图；主切片 h1_c500_dense', '有了真值图，才能检验“修图”'],
       ['P2 修图闭环', '11-29/30', 'gomo_audit 无标签审计 + 修复（71）；CPiRi 注意力（60/61）；方向可辨识性（90/91）', '修复器从不改图（F1）；数据推不出方向（C2）'],
       ['P3 重新定题', '11-30', '“真实路网图贡献了什么？”三论点 C1/C2/C3；坏传感器复原（73–76）；新传感器（77/78）', '修图没有收益空间，价值问题本身更有发表价值'],
       ['P4 加固证据', '11-30/12-01', '节点ID对照（82 nid/true_nid）、多架构（85）、场景分层（84）、跨切片/跨数据集复制（79）、kriging SOTA（86）', '回应“只测了 DCRNN / 只有一个数据集 / 没比 SOTA”'],
       ], cw=[1.1, .8, 3.6, 2.6])
para('数据集与设置统一约定：预测任务 12 步输入 → 12 步输出；时间顺序切分 GO-MO 70/10/20、PEMS 60/20/20；零值=缺失，在损失和指标里掩掉；'
     'GO-MO 主切片 <b>h1_c500_dense</b> = 2024 年 1–6 月、500 个传感器、1595 条有向边、边长中位数 538 m。')

# ---------------- §2
h1('2　当前进展总表')
h2('2.1　已完成')
table([['模块', '脚本', '结果文件', '状态 / 要点'],
       ['数据导入、匹配、切片', '30, 31, 33', 'data/gomo/match.npz, slice_*/', '完成。共 19 个切片；主切片 h1_c500_dense；新增 h1_hwy / h1_urb（各 350 点，12-01）'],
       ['DCRNN 基线 + 冻结图漂移', '40, 41', 'results/dcrnn/, frozen_*.json', '完成。cal 特征比 tod 好约 4 MAE；图损坏 20% → MAE 123–196'],
       ['审计/修复闭环', 'gomo_audit, 71', 'results/audit/', '完成，负结果 F1：修复后 MAE = 损坏 MAE'],
       ['CPiRi 端到端 + 注意力', '60, 61', 'results/cpiri/, 61_attn_*.json', '完成。CPiRi val 73.0，不如缓存 Sundial + Transformer（72）的 62.3'],
       ['Transformer 图消融 / 复原 / 新传感器', '70, 72–78', 'results/cpiri_graph/, 75_*, 76_*, 78_*', '完成（v2，已修归一化泄漏）'],
       ['方向可辨识性', '90, 91', '90_*.json, 91_*.json', '完成：方向准确率 0.58；右手规则 0.94'],
       ['采样间隔 × 图/ID（DCRNN）', '82, 83', 'results/resolution_v2/', '完成：PEMS04/08 × 5/15/30/60 + GO-MO × 15/30/60，四种图设置 × 3 种子'],
       ['场景分层', '84', '84_scenario_eval.json', '<b>已用最终 82 结果重跑</b>（12-01 10:59），含 nid→true_nid 对'],
       ['多架构', '85', 'results/zoo/', '完成：GWNet(6 设置)、STID(4 设置) × PEMS04/08(5,15) + GO-MO 15'],
       ['C3 复制', '79', '79_newsensor_replicate.json', '完成：6 个 GO-MO 切片 + PEMS04/08（5、15 min），10 次划分'],
       ['AGCRN 复现', '80', 'results/agcrn/', 'PEMSD4 19.68 ≈ 论文；PEMSD8 17.12（论文 ~15.95）'],
       ], cw=[1.7, .9, 2.0, 3.6])
h2('2.2　运行中（12-01 12:15 查询 squeue）')
bl([f'<b>86 kriging</b>：IGNNK 已全部完成（3 数据集 × 10 划分）；INCREASE 还在跑（GO-MO road/euclid 划分 6–9，PEMS04/08 部分划分）。当前共 {len(KR)} 个结果文件。',
    '<b>82 / 85 在 h1_hwy 切片</b>：DCRNN identity 只完成 1 个种子、nid 2 个；STID 4 设置已完成。',
    '另外 3 个 cpuq 作业（a0.05_L100… 等，已运行 5 天 18 小时）不属于本项目脚本，请确认是否仍需要。'])
h2('2.3　未完成 / 失败')
table([['项', '状态', '原因 / 处理'],
       ['92 方向可辨识性 × 采样间隔（C2 跨分辨率，U3）', '作业 220537 超时，无结果', '需要拆分（每个数据集/间隔一个作业）或向量化 lag-corr'],
       ['86 INCREASE 早期失败', '已绕过', 'torch 原生 triton 内核在本集群编译失败 → slurm 里设 TORCH_DISABLE_NATIVE_JIT=1'],
       ['thesis_package 图表', '过时', 'Fig1 单种子；Fig2/Fig3 生成于 82 跑完之前 → 需重跑 make_figures.py'],
       ['72 Transformer 3 种子 + “图+ID”', '未做', 'Fig1 / C1.1 的 Transformer 证据目前只有种子 0'],
       ['“路网邻居先验 + 学习残差”方法', '未实现', 'C3 的方法性贡献候选'],
       ], cw=[2.6, 1.6, 3.6])
para('<b>已核实的疑点：</b>79 中 h1_c500_learned 与 sw_h1_500_q0.8_g0.95_n1 数字完全相同——两者的 graph.npz 和 flow.npy 逐字节相同，'
     '因为参数相同（learned, N=500, q≥0.8, good≥0.95, 名称过滤），是同一切片的两个名字，不是 bug。论文中只报一次。')

# ---------------- §3
h1('3　结论与关键数字')
fig(FP, '图 1　代码与论证的整体流程：数据层（30→31→33）产出切片；实验脚本按论点 C1/C2/C3/F 分组；汇总脚本写 results/*.json，作图脚本只从 results 读数。')
h2('C1　有历史的传感器：图的收益主要是“节点身份”')
rows = [['数据 / 间隔', '无图无ID', '只加ID', '只加图', '图+ID', 'ID 拿回的收益比例', '图在 ID 之上再降']]
for ds, dt in [('gomo', 15), ('gomo', 30), ('gomo', 60), ('PEMS04', 5), ('PEMS04', 15), ('PEMS04', 30), ('PEMS04', 60),
               ('PEMS08', 5), ('PEMS08', 15), ('PEMS08', 30), ('PEMS08', 60)]:
    a, b = share(ds, dt)
    rows.append([f'{ds} {dt} min'] + [f(r((ds, dt, g))[0], 2) for g in ('identity', 'nid', 'true', 'true_nid')] + [f'{100 * a:.0f}%', f'{100 * b:.1f}%'])
table(rows, cw=[1.4, 1, 1, 1, 1, 1.3, 1.3], hl={1, 2, 3})
SH = [share(d, t) for d in ('gomo', 'PEMS04', 'PEMS08') for t in (5, 15, 30, 60) if (d, t, 'nid') in RES]; SH_A = [a for a, b in SH]; SH_B = [b for a, b in SH]
para('表 1　DCRNN 测试 MAE（全部 12 步, 3 种子均值; 来自 results/resolution_v2）。“ID 拿回的收益比例” = (无图 − 只加ID)/(无图 − 只加图)；“图在 ID 之上再降” = (只加ID − 图+ID)/只加ID。', 'cap')
fig(F1, '图 2　左：DCRNN 各设置相对“无图无ID”的 MAE。右：STID / GWNet（85）。在 STID 上“只加图”明显不如“只加ID”，“图+ID”≈“只加ID”。')
rows = [['模型 / 数据', '无图无ID', '只加ID', '只加图', '图+ID', '其他']]
for ds, dt, m in [('gomo', 15, 'stid'), ('gomo', 15, 'gwnet'), ('gomo_h1_hwy', 15, 'stid'), ('PEMS04', 15, 'stid'), ('PEMS04', 15, 'gwnet'), ('PEMS08', 15, 'stid'), ('PEMS08', 15, 'gwnet')]:
    g = lambda x: f(ZOO[(ds, dt, m, x)][0], 2) if (ds, dt, m, x) in ZOO else '–'
    rows.append([f'{m.upper()} {ds} {dt}'] + [g(x) for x in ('none', 'nid', 'true', 'true_nid')] +
                [f'adp {g("adp")} / 图+adp {g("true_adp")}' if m == 'gwnet' else ''])
table(rows, cw=[1.6, .9, .9, .9, .9, 1.8])
para('表 2　多架构（85, 3 种子）。GWNet 的“自适应邻接 adp”本质上也是节点嵌入生成的图，单独用就接近或优于真实路网。', 'cap')
bl([f'<b>结论 C1.1（加固后）：</b>在 11 个 DCRNN 配置上，只加节点 ID 就拿回了“加图”收益的 {100*min(SH_A):.0f}–{100*max(SH_A):.0f}%（表 1 倒数第二列，&gt;100% 表示 ID 比图还好）；在 ID 之上，路网图再降 {100*min(SH_B):.1f}–{100*max(SH_B):.1f}%（GO-MO 4–8%）。STID 上图甚至替代不了 ID（GO-MO 75.9 vs 64.8），图+ID ≈ 只加ID（64.5）。',
    '<b>C1.2 场景（84 重跑后）：</b>“图在 ID 之上”的收益集中在常规时段和远期步：GO-MO 15min 常规时段 +11.5%，非常规（偏离最大 10%）−9.0%；第 1 步几乎为 0。所以图补充的是“规律”，而不是突发事件的实时传播。',
    '<b>C1.3 脆弱性：</b>DCRNN 冻结后用错 20% 的图 → MAE 123–196（干净 68.9）；Transformer 78–81（不用图 64.6）；加图损坏增强后 73。'])
h2('C2　有向路网无法从 15 分钟数据中恢复')
bl(['边是否存在：流量相关 AUC 0.71，换成“距离相当的非边”只剩 0.65（占有率 0.55）→ 能力主要来自“离得近”。',
    '方向：1467 条单行边上滞后相关准确率 0.58（Granger 0.53）；越长越差（最长 10% 只有 0.48），与“传播延迟”假设相反。物理原因：边长中位数 538 m ≈ 65 s 行程，而采样间隔 900 s。',
    '地图几何（右手规则）判断传感器在道路哪一侧：0.94；数据 0.64–0.68；规则+数据逻辑回归 0.94（数据从未推翻规则）。',
    '<b>缺口：</b>跨采样间隔（PEMS 5 min）的同一检验（92）尚无结果。'])
IG = np.array(KRA[('gomo', 'ignnk', 'road')]).mean(0); IG4 = np.array(KRA[('PEMS04', 'ignnk', 'road')]).mean(0); NB = NS79['h1_c500_dense|15']['res']['nbr_graph']
story.append(CondPageBreak(110 * mm)); h2('C3　没有历史的传感器：路网邻居不可替代（仅限“当前状态估计”）')
fig(F3, '图 3　GO-MO 主切片上留出 20% 传感器。绿色 = 路网邻居平均；灰色 = 其他非学习方法；蓝色 = 学习型 kriging SOTA（86）。原始 MAE 上 IGNNK(road) 最好，但只比形状时非学习的路网邻居平均最好。')
rows = [['数据集 / 切片', 'nbr_graph 原始 / 形状', 'knn_euclid 形状', 'knn_match 形状', 'global_tow 形状', 'IGNNK road 原始 / 形状', 'INCREASE road 原始 / 形状']]
for key, kds in [('h1_c500_dense|15', 'gomo'), ('h1_c500_learned|15', None), ('sw_h1_500_nearest_g0.6|15', None), ('c200_learned|15', None), ('PEMS04|5', 'PEMS04'), ('PEMS08|5', 'PEMS08')]:
    d = NS79[key]['res']; s = lambda n, k='shape': f(d[n][k][0]) if n in d else '–'
    kr = lambda m: (lambda a: f'{a[0]:.1f} / {a[1]:.1f} (n={len(KRA[(kds, m, "road")])})')(np.array(KRA[(kds, m, 'road')]).mean(0)) if kds and (kds, m, 'road') in KRA else '–'
    rows.append([key.replace('|', ' ') + ' min', f'{s("nbr_graph", "raw")} / {s("nbr_graph")}', s('knn_euclid'), s('knn_match'), s('global_tow'), kr('ignnk'), kr('increase')])
table(rows, cw=[1.7, 1.3, .9, .9, .9, 1.5, 1.5])
para('表 3　新传感器当前状态估计（79: 10 次 20% 留出划分；86 与 79 使用同一 rng(777+h) 划分，可配对；INCREASE 仍在跑，n 为已完成划分数）。“形状” = 每个传感器做一次最小二乘仿射校准 a·p+b 后的 MAE，只衡量时间变化形状。', 'cap')
bl(['GO-MO 全部 6 个切片：路网邻居平均在形状上都胜过同样邻居数的直线 kNN（knn_match），提升 8–14，95% CI 不含 0。',
    f'对比 SOTA：IGNNK 在<b>原始 MAE</b>上更好（GO-MO {IG[0]:.0f} vs {NB["raw"][0]:.0f}；PEMS04 {IG4[0]:.1f} vs {NS79["PEMS04|5"]["res"]["nbr_graph"]["raw"][0]:.1f}），但<b>形状</b>上更差（GO-MO {IG[1]:.0f} vs {NB["shape"][0]:.0f}）——学习模型学到了平均水平，没学到新点的时间形状。论文里必须两个指标并列报告，不能只说“全面胜出”。',
    'PEMS08 例外：全网周均值（global_tow）形状 27.3 好于路网邻居 29.7 → C3 在 PEMS08 不成立，需要如实写进局限。',
    '边界：对新传感器做<b>未来预测</b>时，没有方法在形状上超过全网周均值（≈116）；C3 只适用于虚拟传感/补全。'])
h2('F　被证伪的路线（答辩时的“我们也试过”）')
table([['编号', '原假设', '结论'],
       ['F1', '检测并修复图错误能提升预测', '71：修复器从未改动图，修复后 MAE = 损坏 MAE'],
       ['F2', '几何有歧义的地方图更有用', '76：几何→图的收益仅 0.4%，与各歧义指标相关 ≈ 0'],
       ['F3', 'METR-LA 的拥堵波方向规律在 GO-MO 成立', '50：起点判断 ≈ 0.50'],
       ['F4', '复原坏传感器时图明显有帮助', '图 60.8 vs 几何 61.5；且模型隐含节点身份'],
       ['F5', '路网必须完整稠密', '删 20% 边重训 69.4 ≈ 真图 68.8；稀疏匹配图不差于稠密图'],
       ['F6/F7', '学习模型对新点更好 / 最佳预测必须用图', '均不成立（C3.3 / C1.1）'],
       ], cw=[.6, 2.6, 4])

# ---------------- §4
h1('4　下一步（按优先级）')
table([['优先级', '任务', '具体做法', '产出 / 判定标准', '估计耗时'],
       ['P0', '收齐 86 INCREASE', '等作业完成；用 build 脚本自动重算表 3；检查失败的划分并补交', 'INCREASE 10 划分 × 3 数据集 × 关系', '≤1 天（GPU 排队）'],
       ['P0', '补齐 h1_hwy 的 82 DCRNN 种子', '补交 identity s0/s2、nid 缺的种子', '高速子网 C1 是否同样成立', '数小时'],
       ['P0', '重跑论证包图表', '.venv/bin/python thesis_package/code/make_figures.py；再跑 build_pdf.py', 'Fig2 绿线、Fig3(b) 用最终 82/84', '10 分钟'],
       ['P1', '92 跨分辨率方向检验（U3）', '按 数据集×间隔 拆成独立作业，或只算 lag-1 相关矩阵（向量化）', '方向准确率是否随 Δt/行程时间 比值下降 → C2 升级为一般规律', '0.5 天'],
       ['P1', '72 Transformer 3 种子 + 图+ID', 'GRAPH=none/bias × NODEID=0/1 × 种子 0/1/2', 'Fig1 单种子问题解决', '1 天'],
       ['P1', 'C3 方法：路网邻居先验 + 学习残差', 'nbr_graph 估计作为输入通道/残差基线，喂给 IGNNK 或 72 HOLDOUT 模型', '形状 MAE 低于 nbr_graph（94）且原始 MAE 低于 IGNNK（309）', '2–3 天'],
       ['P2', 'h1_urb 切片对照', '与 h1_hwy 相同的 82/85/79', '“城市 vs 高速”图价值差异', '1 天'],
       ['P2', 'PEMS08 例外的诊断（U2）', '按事件画预测曲线；看 global_tow 为何胜出（站点同质？）', '局限段落有解释', '0.5 天'],
       ['P2', '写作', '按 thesis_package/README 的 C1/C2/C3 框架写论文初稿', '—', '持续'],
       ], cw=[.6, 1.6, 2.6, 2.3, 1])
para('<b>论文主张需要同步修正的两处：</b>（1）C1 的措辞改为“大部分（DCRNN 上 75–100%）可被节点身份替代，图在其上再贡献约 0–17%”；'
     '（2）C3 的措辞改为“在时间形状上优于学习模型和 kriging SOTA；绝对水平上 IGNNK 更好；PEMS08 不成立”。')

# ---------------- §5
h1('5　代码体系：分层整理')
para('scripts/ 下共 31 个 .py（约 3000 行）。编号表示实验顺序：3x 数据，4x 基线，5x–6x CPiRi/波，7x Transformer 与复原，8x 价值分析，9x 方向。'
     '所有脚本通过命令行参数 + 环境变量配置，通过 slurm/*.sh 提交，结果写到 results/，日志到 logs/。下表把每个文件归到一层，并标出它是否属于“论文必需”。')
h2('5.1　共享库（被其他脚本 import）')
table([['文件', '行数', '作用', '关键函数 / 设计'],
       ['gomo_common.py', '61', 'OSM 路网读取为扁平有向边表；传感器表；文本归一化；方位角工具', 'load_rng(), load_sensors(), tangent(), angdiff()；MAIN = 干道等级集合'],
       ['gomo_graph.py', '49', '真实有向传感器图：first-hit 收缩', 'first_hit(): 每个传感器沿有向干道做 Dijkstra，碰到的第一个下游传感器连边（≤3 km、禁止掉头）；kernel_weights(): 高斯核权重'],
       ['gomo_corrupt.py', '44', '可复现的图损坏', 'del / adddist（按距离分箱的难负例）/ addrand / rev（翻转单行方向）；spec 字符串 “mode:P:SEED”'],
       ['gomo_calendar.py', '40', '日历特征（不含任何交通数据，无泄漏）', 'tod / cal（星期 one-hot + 马德里节假日 + 学校假期）'],
       ['gomo_audit.py', '174', '无标签图审计与修复（F1 的被检验方法）', '交叉拟合 HistGB 的“存在”与“方向”两个模型；自损坏选阈值'],
       ['dcrnn.py', '72', 'DCRNN（按官方 TF 实现）+ 可选节点 ID 嵌入', 'supports_from_adj(), DGConv（K 步扩散）, DCGRUCell, DCRNN(emb_dim)；masked_mae()'],
       ], cw=[1.3, .4, 2.4, 3.6])
h2('5.2　数据层（只需跑一次）')
table([['文件', '输入 → 输出', '说明'],
       ['30_gomo_ingest.py', '年度 CSV → traffic_2024.parquet, 30_quality_2024.npz', '流式 5M 行/块写 parquet；每传感器每月“好读数”比例'],
       ['31_gomo_match.py', 'OSM + 传感器表 → match.npz, sensor_to_rng.csv', '阶段 A：GBDT 选路（弱标签 = osm_name）；阶段 B：方向（名字中的方向标记，否则右手规则）；置信度 q = q_road·q_dir。只用几何/元数据，不用交通数据（避免循环论证）'],
       ['33_gomo_slice.py', 'match + parquet → slice_TAG/{flow,occ}.npy, graph.npz, validation.json', '选点（learned 模式：从市中心在 first-hit 图上长出连通区域），在所选点上重算真实图，切时间段，并输出验证统计（相关性 lift 等）'],
       ], cw=[1.5, 2.6, 3.6])
h2('5.3　实验层（按论点）')
table([['论点', '文件', '做什么', '必需?'],
       ['C1', '82_resolution.py', 'DCRNN × 图设置 identity/nid/true/true_nid × 采样间隔 × 数据集（核心）', '★'],
       ['C1', '85_model_zoo.py', 'GWNet / STID 的同一组对照', '★'],
       ['C1', '84_scenario_eval.py', '用 82 的 checkpoint 做场景分层（常规/非常规、高峰、步长、度数）', '★'],
       ['C1', '40_train_dcrnn.py, 41_frozen_eval.py', 'GO-MO 上 DCRNN 训练（任意损坏图）与冻结模型图漂移评估', '★（C1.3）'],
       ['C1/C3', '72_cpiri_graph.py', '缓存 Sundial 特征 + 图感知 Transformer；开关：GRAPH, AUG, NODEID, TARGET=recon, HOLDOUT', '★'],
       ['C1/C3', '70_sundial_cache.py', '预先缓存冻结 Sundial 的 768 维隐状态（72 的输入）', '★'],
       ['C2', '90_dir_feasibility.py, 91_dir_tiebreak.py, 92_dir_resolution.py', '数据能否推出边/方向；规则 vs 数据；跨采样间隔', '★'],
       ['C3', '74, 78, 79', '非学习基线（路网邻居、kNN、周均值）与汇总、跨数据集复制', '★'],
       ['C3', '86_kriging.py', 'IGNNK / INCREASE（官方结构移植）在同一留出划分上', '★'],
       ['F', '71_audit_eval.py, 76_error_strata.py, 50_wave_events.py', '修复闭环；误差分层；LWR 波事件', '附录'],
       ['历史', '60_cpiri_train.py, 61_cpiri_attention.py', '端到端 CPiRi 与注意力分析（原提案方法，负结果）', '附录'],
       ['旁支', '80_agcrn_missing.py', 'AGCRN 缺失数据基准复现（ACSC-GCRN 协议）', '可选'],
       ['汇总', '75, 78, 83', '把多次运行的 JSON 汇成表', '★'],
       ], cw=[.6, 2.3, 4, .7])
h2('5.4　整理建议（未自动执行，避免影响运行中的作业）')
bl(['<b>可归档（17 个 .bak 文件）：</b>33_gomo_slice.py.bak(_hwy)、40/41 .bak、72 .bak2–4、79 .bak_dup、82 .bak_nid/.bak_slice、84 .bak/.bak2/.bak_slice、85/86/92 .bak_slice、dcrnn.py.bak_nid → 移到 scripts/_archive/。它们是改动前的备份，当前脚本均已向后兼容（例如 emb_dim=0 与旧 checkpoint 一致）。',
    '<b>重复代码：</b>82、84、85 中“读数据 + 聚合 + 切分”的 15 行完全相同（84 注释写着 “== 82_resolution.py”）。建议抽成 gomo_common.load_series(DS, DT) → (V, W, SPLIT)，三处调用；改动前先让运行中的 82/85 作业结束。',
    '<b>指标函数重复：</b>“形状 MAE（仿射校准）”在 72、78、79、86 各写一次，建议统一为一个 metrics.shape_mae()。',
    '<b>硬编码路径：</b>所有脚本写死 P = /home/pzhou27/project/ML_task；若要开源，改为环境变量或相对路径。',
    '<b>旧结果目录：</b>results/resolution（v1，调度采样 bug）已失效，建议改名 results/_invalid_resolution_v1 防误用。'])

# ---------------- §6
h1('6　核心代码精讲（提炼必要部分）')
h3('6.1　真实有向图：first-hit 收缩（gomo_graph.first_hit）')
code('''
for a, p in enumerate(keep):                       # every kept sensor
    e0, s0 = snap_e[p], pos[a]                     # its OSM edge and position along it (m)
    ahead = sensors on e0 downstream of s0
    if ahead: A[a, first] = True; continue         # next sensor on the same edge
    pq = [(L[e0]-s0, flag=0, f) for f in out_edges(v[e0]) if not U-turn]
    while pq:                                      # Dijkstra over directed arterial edges
        d, flag, f = heappop(pq)
        if f has sensors:
            b = first sensor on f
            if not flag and d + s_b <= 3000: A[a, b] = True   # only the FIRST sensor hit on this path
            flag = 1                                          # later hits on this path are behind a sensor
        push successors of f (no U-turn)
''')
para('含义：i→j 当且仅当从 i 沿有向干道的最短路径到达 j 之前不经过别的保留传感器。这正是 DCRNN 扩散假设的拓扑（流量从上游传到下游）。'
     'flag 保证“被另一个传感器挡住”的点不连边；CUT = 3 km 防止远距离伪边。重要：图在选定的传感器子集上<b>重新</b>计算，所以 i→j 永远是“保留集合中的第一个下游点”。')
h3('6.2　图损坏生成（gomo_corrupt.corrupt）')
code('''
del:P      remove P*|E| true edges uniformly                    (missing roads)
adddist:P  add P*|E| false edges, distance-matched in 20 bins   (hard negatives: as close as real edges)
addrand:P  add random false edges                               (easy negatives)
rev:P      flip direction of P of the ONE-WAY true edges        (direction recorded wrong)
added edges get weights resampled from true edge weights -> weight cannot reveal the corruption
''')
para('adddist 的“按距离分箱”很关键：否则假边一般很远，任何检测器只靠距离就能识别，结论会被夸大。')
h3('6.3　DCRNN 扩散与节点身份开关（dcrnn.py）')
code('''
S_f = (D_out^-1 W)^T ,  S_b = (D_in^-1 W^T)^T          # forward / backward random walk
DGConv: x -> [x, S x, 2 S (S x) - x, ...] for each S  -> Linear   # K-step Chebyshev-like recursion
DCRNN(emb_dim=16): concat learnable node embedding E[n] to encoder AND decoder input at every step
identity graph  = W := 0 -> supports are all-zero -> each node runs a shared GRU on its own series
''')
para('四种设置的含义：identity = 无图无身份（所有节点共享一个 GRU）；nid = 无图 + 身份向量；true = 路网图；true_nid = 两者都有。'
     '比较 identity→nid 与 identity→true，就能把“图”与“知道自己是哪个传感器”分开，这是 C1 的核心设计。emb_dim=0 时参数与原模型完全一致，旧 checkpoint 可直接加载。')
h3('6.4　采样间隔聚合与调度采样修正（82_resolution.py）')
code('''
B = V[:T0].reshape(-1, k, N); cnt = (B > 0).sum(1)
V = where(cnt > 0, B.sum(1) / cnt, 0)          # mean of NON-missing base steps; empty block stays missing
SS_SCALE = 375 / batches_per_epoch             # teacher-forcing decay measured in "METR-LA epochs"
model(x, sups, y, batches_seen * SS_SCALE)
''')
para('聚合时只平均非缺失值，否则缺失的 0 会把粗粒度值拉低。SS_SCALE 修正了 v1 的 bug：DCRNN 的 teacher forcing 按 batch 数衰减，粗间隔每 epoch 的 batch 少得多，'
     '不修正就会一直处于 teacher forcing，使不同 Δt 不可比。v1 结果因此作废，现在只用 results/resolution_v2。')
h3('6.5　新传感器评估：形状 MAE 与路网邻居估计（79 / 72 / 86 共用逻辑）')
code('''
hm = rng(777 + h).permutation(N)[:0.2N]        # held-out sensors: never seen in train or val
nbr_graph[j](t) = mean_{k in seen, k ~ j in undirected road graph, V[t,k] > 0} V[t,k]
                  (fallback: 2-hop neighbours, else network time-of-week mean)
shape_mae: per sensor fit y ~ a*p + b by least squares, MAE of the fitted series   # level removed
raw_mae  : |p - y| directly
''')
para('为什么要两个指标：同一条路上相邻检测器的流量可能因车道数差好几倍，绝对水平从邻居推不出（所有方法原始 MAE 都在 310–450）。'
     '形状 MAE 用了测试期真值做校准，是理想化指标；论文里要说明实际部署可用少量人工计数校准水平。86 与 79 用同一个 rng(777+h)，所以学习模型和非学习基线在同一批新传感器上配对比较。')
h3('6.6　图感知 Transformer（72_cpiri_graph.py）的开关')
code('''
token_i = W_h * Sundial(h_i) + W_x * [x_i, mask_i] + W_c * calendar(t) [+ W_s * struct_i] [+ nid_i]
attn_ij = q_i.k_j / sqrt(d) + MLP(e_ij)[layer, head] + gamma[layer, head] * A_obs[i, j]
GRAPH=none|bias  AUG=0|1 (corrupted-graph augmentation)  NODEID=0|1
TARGET=fcst|recon  NMISS (node-level missingness)  HOLDOUT=0.2 (inductive new sensors, data pair feats zeroed)
''')
para('一个脚本覆盖了预测（C1）、坏传感器复原（F4）、新传感器（C3）三类实验，靠环境变量切换；slurm/73_recon.sh 和 77_newsensor.sh 定义了各变体（none / id / geo / graph / graphonly / all, 以及 _aug）对应的开关组合。')

# ---------------- §7
h1('7　复现命令（在项目根目录）')
code('''
# data (CPU)
sbatch slurm/30_ingest.sh                      # CSV -> parquet + quality
.venv/bin/python scripts/31_gomo_match.py       # matcher
sbatch slurm/33_slice_main.sh                   # main slice h1_c500_dense (GOODMIN=0.6 NAMEFILT=1, Jan-Jun, N=500)

# C1
sbatch -J res_gomo_15_nid_s0 slurm/82_resolution.sh gomo 15 nid 0      # DATASET DT GRAPH SEED
sbatch -J z_gomo_15_stid_nid_s0 slurm/85_zoo.sh gomo 15 stid nid 0     # DATASET DT MODEL GRAPH SEED
.venv/bin/python scripts/83_resolution_summary.py ; sbatch slurm/84_scenario.sh

# C2
.venv/bin/python scripts/90_dir_feasibility.py ; .venv/bin/python scripts/91_dir_tiebreak.py h1_c500_dense

# C3
sbatch -J new_recon_graph_h0 slurm/77_newsensor.sh recon graph 0       # TARGET VARIANT HSEED
.venv/bin/python scripts/78_newsensor_summary.py ; .venv/bin/python scripts/79_newsensor_replicate.py
sbatch -J k_gomo_ignnk_road_h0 slurm/86_kriging.sh gomo ignnk road 0 0 # DATASET MODEL REL SPLIT SEED

# figures + this report
.venv/bin/python thesis_package/code/make_figures.py
PYTHONPATH=<reportlab dir> .venv/bin/python report/build_progress_report.py
''')

# ---------------- §8
h1('8　已知问题与有效性威胁')
table([['问题', '影响', '应对'],
       ['Transformer（72）证据只有单种子', 'C1.1 中 Transformer 那行', '补 3 种子（§4 P1）'],
       ['“形状 MAE”用测试期真值校准', 'C3 是理想化指标', '同时报告原始 MAE 与相关系数；说明少量人工计数可校准'],
       ['C3 在 PEMS08 不成立；IGNNK 原始 MAE 更好', 'C3 不能写成“全面胜出”', '如实写入；把 C3 限定为“时间形状”'],
       ['图错误是人为模拟', 'C1.3 的外推性', '补充匹配器自身置信度低的边作为“真实错误”的案例'],
       ['方向检验只在 15 min', 'C2 可能被质疑为数据集特例', '92 跨分辨率（§4 P1）'],
       ['GPU 为 A4000/A5000（非 A100）', '耗时；torch 原生 triton 编译失败', 'TORCH_DISABLE_NATIVE_JIT=1；拆分作业'],
       ['82/84/85 数据准备重复三份', '改一处忘改另一处的风险', '抽共享函数（§5.4）'],
       ], cw=[2.4, 2.2, 3])
para('附：本报告由 report/build_progress_report.py 生成；表 1–3 和图 2–3 的数字在生成时从 results/ 读取，结果更新后重跑即可。')


# ============================== build ==============================
def deco(c, d):
    c.saveState(); c.setFont('CJK', 7.5); c.setFillColor(INK2)
    c.drawString(17 * mm, 10 * mm, latwrap('') or ''); c.setFont('LAT', 7.5)
    c.drawRightString(A4[0] - 17 * mm, 10 * mm, f'{d.page}'); c.drawString(17 * mm, 10 * mm, 'Graph value study - progress report 2026-12-01')
    c.restoreState()


doc = BaseDocTemplate(PDF, pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                      title='真实路网图到底贡献了什么？进展与代码说明', author='ML_task')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height)], onPage=deco)])
doc.build(story)
print('wrote', PDF)
