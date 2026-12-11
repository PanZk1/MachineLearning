"""Build the beginner explainer PDF: thesis_package/explainer/project_explainer.md -> thesis_package/explainer/project_explainer.pdf
Placeholders in the markdown: [[FIG:model]] (drawn here), [[FIG:fig10]], [[FIG:fig11]], [[FIG:fig12]], [[TABLE:main]], [[TABLE:stid]],
[[TABLE:density]], [[TABLE:pems]] (tables are filled from results/111/112/113 json -- no numbers typed by hand).
EXPLAINER_LANG=en builds the English version from project_explainer_en.md -> project_explainer_en.pdf (appendix: slides_outline_v4_en.md).
Usage: PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_explainer.py"""
import os, json, datetime
PKC = os.path.dirname(os.path.abspath(__file__))
src = open(f'{PKC}/build_pdf.py', encoding='utf-8').read()
exec(src[:src.index('# ------------------------------------------------------------------ logic framework diagram')])  # fonts, styles, md(), table()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from reportlab.lib.utils import ImageReader
EN = os.environ.get('EXPLAINER_LANG', 'zh') == 'en'; SFX = '_en' if EN else ''
EXP = f'{PK}/explainer'; OUT = f'{EXP}/project_explainer{SFX}.pdf'; P = '/home/pzhou27/project/ML_task'
t_ = lambda zh, en: en if EN else zh
plt.rcParams['font.family'] = ['DejaVu Sans', 'Droid Sans Fallback']


def model_png(path):
    fig, ax = plt.subplots(figsize=(8.2, 3.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis('off')

    def box(x, y, w, h, t, fc, ec, s=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=s, color='#191919', linespacing=1.35)

    def arr(a, b, c='#666666'):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, color=c, lw=1))
    box(1, 27, 22, 11, t_('本检测器自己的数据\n最近 3 小时 + Sundial\n3.5 天摘要 + 节点 ID + 日历', 'This detector\'s own data\nlast 3 h + Sundial 3.5-day\nsummary + node ID + calendar'), '#eeeeee', '#8a8a8a', 7.2)
    box(1, 4, 22, 11, t_('真实路网上的邻居\n上游 / 下游，1 跳 / 2 跳\n（只用当前有数据的邻居）', 'Neighbours on the real road graph\nupstream / downstream, 1 / 2 hops\n(only those with data now)'), '#e6f0fc', '#257de0', 7.2)
    box(30, 27, 18, 11, t_('路径 A\n4 层 Transformer\n（不用图）', 'Path A\n4-layer Transformer\n(no graph)'), '#f5f5f5', '#8a8a8a', 7.6)
    box(30, 4, 18, 11, t_('路径 B\n邻居加权平均 + MLP\n（不看自己的数据）', 'Path B\nneighbour weighted mean + MLP\n(never sees own data)'), '#e6f0fc', '#257de0', 7.6)
    box(30, 16.5, 18, 8, t_('门控 g（0–1）\n输入：缺了多少、断了多久、\n邻居覆盖率', 'Gate g (0–1)\ninput: how much is missing,\nhow long down, neighbour coverage'), '#e3f7f2', '#00b894', 6.6)
    box(57, 15, 19, 11, t_('预测 =\n(1−g)·A + g·B', 'Forecast =\n(1−g)·A + g·B'), '#e3f7f2', '#00b894', 9)
    box(82, 15, 17, 11, t_('未来 3 小时\n每 15 分钟的流量', 'Flow every 15 min\nfor the next 3 h'), '#ffffff', '#191919', 7.6)
    arr((23.6, 32.5), (29.4, 32.5)); arr((23.6, 9.5), (29.4, 9.5)); arr((23.6, 30), (29.4, 21), '#00b894')
    arr((48.6, 32.5), (56.6, 23), '#8a8a8a'); arr((48.6, 9.5), (56.6, 18), '#257de0'); arr((48.6, 20.5), (56.6, 20.5), '#00b894')
    arr((76.6, 20.5), (81.4, 20.5))
    ax.text(57, 6, t_('检测器正常：g 小，主要信自己\n检测器断线：g 大，主要信路网邻居', 'Detector OK: g small, trust itself\nDetector down: g large, trust road neighbours'), fontsize=7.2, color='#00866b', va='center')
    fig.savefig(path, dpi=220, bbox_inches='tight'); plt.close(fig)


def fig(p, cap, width=W):
    iw, ih = ImageReader(p).getSize(); h = width * ih / iw
    if h > 120 * mm: width, h = width * 120 * mm / h, 120 * mm
    return [CondPageBreak(h + 20 * mm), Image(p, width=width, height=h), Paragraph(inline(cap), S['cap']), Spacer(1, 8)]


SUM = json.load(open(f'{P}/results/111_dual_summary.json')); T = SUM['table']
COLS = [('S0|all', t_('输入完整（S0）', 'Complete input (S0)')), ('S2|clean12', t_('真实断线场景：输入完整', 'Real outages: input complete')),
        ('S2|down<1h', t_('断线 <1 小时', 'Down <1 h')), ('S2|down1-24h', t_('断线 1–24 小时', 'Down 1–24 h')),
        ('S2|down>=1d', t_('断线 ≥1 天', 'Down ≥1 day')), ('S2|all', t_('真实断线场景：全部', 'Real outages: all'))]


def cell(k, c):
    v = T[k][c]; return f"{v['mean']:.2f}" + (f" ± {v['sd']:.2f}" if 'sd' in v else '')


def mk_table(rows):
    out = [[t_('模型', 'Model')] + [n for _, n in COLS]]
    for k, name in rows:
        if k in T: out.append([name] + [cell(k, c) for c, _ in COLS])
    return table(out)


MAIN = [('profile', t_('日历均值曲线（不用实时输入）', 'Calendar profile (no live input)')), ('tf_self', t_('只用自身历史（路径 A）', 'Own history only (path A)')),
        ('graph_true', t_('只用路网邻居（路径 B）', 'Road neighbours only (path B)')), ('tf_flat_true', t_('两路揉在一起（扁平融合）', 'Both mixed in one model (flat fusion)')),
        ('tf_gate_shuffle', t_('门控 + 打乱边', 'Gate + shuffled edges')), ('tf_gate_euclid', t_('门控 + 欧氏 kNN 图', 'Gate + Euclidean kNN graph')),
        ('tf_gate_true', t_('**门控 + 真实路网（本文）**', '**Gate + real road graph (ours)**'))]
STIDR = [('stid_clean', t_('STID 原版（只用干净数据训练）', 'STID off-the-shelf (trained on clean data)')), ('stid_self', t_('STID + 同样的断线掩码训练', 'STID trained with the same outage masks')),
         ('stid_gate_euclid', t_('STID + 门控 + 欧氏 kNN 图', 'STID + gate + Euclidean kNN graph')), ('stid_gate_true', t_('**STID + 门控 + 真实路网**', '**STID + gate + real road graph**')),
         ('tf_gate_true', t_('门控 + 真实路网（Sundial 版，本文主模型）', 'Gate + real road graph (Sundial version, our main model)'))]


NM = {'S0|all': '输入完整', 'S1_0.3|all': '随机断线 30%（全部）', 'S1_0.3|down<1h': '随机断线的检测器', 'S2|all': '真实断线（全部）',
      'S2|clean12': '真实场景中输入完整', 'S2|gap12': '有缺口', 'S2|down<1h': '断线 <1 小时', 'S2|down1-24h': '断线 1–24 小时', 'S2|down>=1d': '断线 ≥1 天'}
if EN: NM = {'S0|all': 'complete input', 'S1_0.3|all': 'random 30% outage (all)', 'S1_0.3|down<1h': 'randomly dropped detectors', 'S2|all': 'real outages (all)',
             'S2|clean12': 'complete input within real outages', 'S2|gap12': 'with gaps', 'S2|down<1h': 'down <1 h', 'S2|down1-24h': 'down 1–24 h', 'S2|down>=1d': 'down ≥1 day'}


def stid_block():
    if EN: return stid_block_en()
    if 'stid_gate_true' not in T:
        return [Paragraph(inline('（STID 对照实验尚未完成，结果出来后重新生成本 PDF。）'), S['body'])]
    out = [Paragraph(inline('STID（CIKM 2022）是顶会上很强的基线：只用节点 ID、时段、星期嵌入和几层 MLP，不用图。'
                            '我们把它放进完全相同的测试窗口和真实断线掩码下，并按原论文的设置训练（Adam 2e-3，每个 15 分钟窗口都参与训练）。'
                            '"STID + 门控"是把 STID 当作路径 A，再接上我们的路网邻居路径 B 和门控。'), S['body'])]
    out += mk_table(STIDR)
    d = SUM.get('stid_gate_vs', {}); lines = []
    for k, nm in [('stid_clean', 'STID 原版'), ('stid_self', '掩码训练的 STID')]:
        if k in d:
            x = d[k]
            lines.append(f"相对{nm}：断线 ≥1 天 {x['S2|down>=1d']['stidgate_minus_cfg']:+.2f}，断线 1–24 小时 {x['S2|down1-24h']['stidgate_minus_cfg']:+.2f}，"
                         f"断线 <1 小时 {x['S2|down<1h']['stidgate_minus_cfg']:+.2f}，输入完整 {x['S0|all']['stidgate_minus_cfg']:+.2f}"
                         f"（负数表示 STID + 门控更好；3 个种子全部更好的项：{'、'.join(NM[c] for c, v in x.items() if v['all_seeds_better']) or '无'}）。")
    if 'stid_gate_euclid' in d:
        x = d['stid_gate_euclid']; lines.append(f"真实路网相对欧氏图：断线 ≥1 天 {x['S2|down>=1d']['stidgate_minus_cfg']:+.2f}，断线 1–24 小时 {x['S2|down1-24h']['stidgate_minus_cfg']:+.2f}。")
    out += [Paragraph(inline('配对差值（STID + 门控 + 真实路网 减去 对照）：'), S['body'])]
    out += [Paragraph(inline(l), S['bullet'], bulletText='•') for l in lines]
    return out


def stid_block_en():
    out = [Paragraph(inline('STID (CIKM 2022) is a strong published baseline: node ID, time-of-day and day-of-week embeddings and a few MLP layers, no graph. '
                            'We evaluate it on exactly the same test windows and real outage masks, trained with the paper\'s settings (Adam 2e-3, every 15-min window used for training). '
                            '"STID + gate" uses STID as path A and attaches our road-neighbour path B and gate.'), S['body'])]
    out += mk_table(STIDR)
    d = SUM.get('stid_gate_vs', {}); lines = []
    for k, nm in [('stid_clean', 'off-the-shelf STID'), ('stid_self', 'mask-trained STID')]:
        if k in d:
            x = d[k]
            lines.append(f"vs {nm}: down ≥1 day {x['S2|down>=1d']['stidgate_minus_cfg']:+.2f}, down 1–24 h {x['S2|down1-24h']['stidgate_minus_cfg']:+.2f}, "
                         f"down <1 h {x['S2|down<1h']['stidgate_minus_cfg']:+.2f}, complete input {x['S0|all']['stidgate_minus_cfg']:+.2f} "
                         f"(negative = STID + gate better; better on all 3 seeds: {', '.join(NM[c] for c, v in x.items() if v['all_seeds_better']) or 'none'}).")
    if 'stid_gate_euclid' in d:
        x = d['stid_gate_euclid']; lines.append(f"real road graph vs Euclidean graph: down ≥1 day {x['S2|down>=1d']['stidgate_minus_cfg']:+.2f}, down 1–24 h {x['S2|down1-24h']['stidgate_minus_cfg']:+.2f}.")
    out += [Paragraph(inline('Paired differences (STID + gate + real road graph minus the comparison):'), S['body'])]
    out += [Paragraph(inline(l), S['bullet'], bulletText='•') for l in lines]
    return out


def density_block():
    f = f'{P}/results/112_density_strata.json'
    if not os.path.exists(f): return [Paragraph(inline(t_('（密度实验尚未完成。）', '(Density experiment not finished yet.)')), S['body'])]
    Dn = json.load(open(f))['density']; qs = sorted(Dn['gate'], key=float)
    hdr = [t_('模型（真实断线检测器上的 MAE）', 'Model (MAE on really-down detectors)')] + [t_(f'额外失效 {float(q) * 100:.0f}%', f'{float(q) * 100:.0f}% extra off') for q in qs]
    rows = [hdr, [t_('日历均值曲线', 'Calendar profile')] + [f"{Dn['gate'][q]['profile_down']:.2f}" for q in qs]]
    for k, zh, en in [('self', '只用自身历史', 'Own history only'), ('flat', '两路揉在一起', 'Both mixed in one model'),
                      ('euclid', '门控 + 欧氏 kNN 图', 'Gate + Euclidean kNN graph'), ('gate', '**门控 + 真实路网**', '**Gate + real road graph**')]:
        rows.append([t_(zh, en)] + [f"{Dn[k][q]['down']:.2f} ± {Dn[k][q]['sd_down']:.2f}" for q in qs])
    rows.append([t_('门控相对只用自身历史', 'Gate vs own history only')] + [f"{(Dn['gate'][q]['down'] / Dn['self'][q]['down'] - 1) * 100:+.0f}%" for q in qs])
    return table(rows)


PEMSR = [('PEMS04_dt5', 'PEMS04 · 5 min'), ('PEMS04_dt15', 'PEMS04 · 15 min'), ('PEMS08_dt5', 'PEMS08 · 5 min'),
         ('PEMS08_dt15', 'PEMS08 · 15 min'), ('h1_c500_dense', t_('GO-MO 城市 · 15 分钟', 'GO-MO urban · 15 min'))]


def pems_block():
    f = f'{P}/results/113_pems_summary.json'
    if not os.path.exists(f): return [Paragraph(inline(t_('（PEMS 实验尚未完成，结果出来后重新生成本 PDF。）', '(PEMS runs not finished yet; this PDF will be regenerated.)')), S['body'])]
    Pm = json.load(open(f)); cols = ['S0|all', 'S2|down<1h', 'S2|down1-24h', 'S2|down>=1d']
    rows = [[t_('数据 · 采样间隔', 'Data · interval'), t_('掩码训练 STID：断线 1–24 小时 MAE', 'Mask-trained STID: MAE down 1–24 h')]
            + [t_('门控变化：', 'Gate change: ') + dict(COLS)[c] for c in cols] + [t_('真实图 − 打乱边（断线 1–24 小时）', 'Real − shuffled graph (down 1–24 h)')]]
    for k, nm in PEMSR:
        if k not in Pm or 'stid_self' not in Pm[k]['diff']: continue
        d = Pm[k]['diff']['stid_self']; sh = Pm[k]['diff'].get('stid_gate_shuffle', {}).get('S2|down1-24h')
        cell_ = lambda x: f"{x['gate_minus']:+.2f} ({x['rel'] * 100:+.0f}%)" + ('*' if x['all_seeds_better'] else '')
        rows.append([nm, f"{Pm[k]['table']['stid_self']['S2|down1-24h']:.2f}"] + [cell_(d[c]) for c in cols] + [cell_(sh) if sh else '—'])
    return table(rows)


model_png(f'{EXP}/fig_model{SFX}.png')
REPL = {'[[FIG:model]]': lambda: fig(f'{EXP}/fig_model{SFX}.png', t_('图 A　双路径门控模型示意图。门控只看"数据可用性"特征，所以它的输出可以直接解读为"此刻该信谁"。',
                                                                   'Figure A. The dual-path gated model. The gate only sees data-availability features, so its output reads directly as "whom to trust right now".'), W * .95),
        '[[FIG:fig10]]': lambda: fig(f'{FIG}/fig10_missing_input_dual_gate.png', t_('图 10　(a) 真实断线下按检测器状态分层的误差（3 个种子，误差线为标准差，n 为样本数）；(b) 门控值随断线时长上升，最不相信打乱的图；(c) 三种场景下的全部样本平均误差。',
                                                                                  'Figure 10. (a) Error under real outages by detector state (3 seeds, error bars = SD, n = samples); (b) the gate value rises with outage length and trusts the shuffled graph least; (c) average error over all samples in three scenarios.')),
        '[[FIG:fig11]]': lambda: fig(f'{FIG}/fig11_data_ablation.png', t_('图 11　在自身历史 AR 基础上加入各类数据后的误差变化（95% 置信区间，按检测器自助法）。绿色 = 显著变好，红色 = 显著变差，灰色 = 不显著。',
                                                                         'Figure 11. Change in error when each data type is added to the own-history AR model (95% CI, detector bootstrap). Green = significantly better, red = significantly worse, grey = not significant.'), W * .85),
        '[[FIG:fig12]]': lambda: fig(f'{FIG}/fig12_density_and_sampling.png', t_('图 12　(a) 额外让更多检测器失效时，真实断线检测器上的误差；(b) 门控相对掩码训练的 STID 的误差降低，PEMS 5 分钟 vs 15 分钟，以及 GO-MO。',
                                                                                'Figure 12. (a) Error on really-down detectors as more detectors are switched off; (b) error reduction of the gate over mask-trained STID, PEMS at 5 vs 15 min, and GO-MO.')) if os.path.exists(f'{FIG}/fig12_density_and_sampling.png') else [],
        '[[TABLE:main]]': lambda: mk_table(MAIN), '[[TABLE:stid]]': stid_block, '[[TABLE:density]]': density_block, '[[TABLE:pems]]': pems_block}
lines = open(f'{EXP}/project_explainer{SFX}.md', encoding='utf-8').read().split('\n'); story, buf = [], []
tmp = f'{EXP}/_part.md'


def flush():
    if buf: open(tmp, 'w', encoding='utf-8').write('\n'.join(buf)); story.extend(md(tmp)); buf.clear()


for L in lines:
    if L.strip() in REPL: flush(); story.extend(REPL[L.strip()]())
    else: buf.append(L)
flush(); os.remove(tmp)
SL = f'{PK}/defense/slides_outline_v4{SFX}.md'
story += [PageBreak(), Paragraph(latwrap(t_('附录　答辩稿 v4（14 页主方案，附 12 / 15 页变体）', 'Appendix: defense slides v4 (14-slide plan, with 12- and 15-slide variants)')), S['h1'])] + md(SL)
title = [Spacer(1, 50 * mm), Paragraph(latwrap(t_('传感器断线时，怎样仍然准确预测城市交通', 'Forecasting City Traffic When Sensors Go Down')), S['title']),
         Paragraph(latwrap(t_('零基础项目讲解（含前置知识与名词解释）', 'A beginner\'s guide, with background knowledge and a glossary')), S['sub']), Spacer(1, 25 * mm),
         Paragraph(latwrap(t_(f'GO-MO 马德里 2024 · 生成日期 {datetime.date.today():%Y-%m-%d} · 表格由 results/111–113 自动生成',
                              f'GO-MO Madrid 2024 · built {datetime.date.today():%Y-%m-%d} · tables generated from results/111–113')), S['sub']), PageBreak()]


def on_pg(c, doc):
    c.saveState(); c.setFont('CJK', 7.5); c.setFillColor(INK2)
    if doc.page > 1:
        c.drawString(18 * mm, 10 * mm, t_('零基础项目讲解', 'Beginner\'s guide')); c.setFont('LAT', 7.5); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f'{doc.page}')
        c.setStrokeColor(RULE); c.setLineWidth(.4); c.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    c.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm, title=t_('零基础项目讲解', 'Beginner\'s guide'), author='')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')], onPage=on_pg)])
doc.build(title + story); print('wrote', OUT)
