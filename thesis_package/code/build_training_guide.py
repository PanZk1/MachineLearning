"""Beginner's training/testing guide PDF: thesis_package/explainer/training_guide.md + 3 diagrams drawn here
(ML pipeline, real-outage mask curriculum, project script flow) -> thesis_package/explainer/training_guide.pdf
Markdown extras handled here: [[FIG:name]] diagram slots and ``` code blocks (shown, CJK-safe).
Usage: PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_training_guide.py"""
import os, datetime, html
PKC = os.path.dirname(os.path.abspath(__file__))
src = open(f'{PKC}/build_pdf.py', encoding='utf-8').read()
exec(src[:src.index('# ------------------------------------------------------------------ logic framework diagram')])  # fonts, styles, md(), table()
import numpy as np
EXP = f'{PK}/explainer'; OUT = f'{EXP}/training_guide.pdf'; TMPD = f'{PK}/../scratch/_guide_figs'; os.makedirs(TMPD, exist_ok=True)
pdfmetrics.registerFont(TTFont('MONO', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'))
CODE = ParagraphStyle('code', fontName='CJK', fontSize=7.4, leading=10.5, textColor=INK, backColor=SOFT, borderPadding=5, spaceBefore=3, spaceAfter=8)
FP = font_manager.FontProperties(family=['Droid Sans Fallback', 'DejaVu Sans'])
BLUE, GREEN, ORANGE, RED, GREY = '#257de0', '#00b894', '#f2a600', '#ec4647', '#8a8a8a'


def code_par(lines):
    out = []
    for L in lines:
        lead = len(L) - len(L.lstrip(' ')); body = latwrap(html.escape(L.lstrip(' '), quote=False)).replace('<font name="LAT">', '<font name="MONO">')
        out.append('&nbsp;' * lead + body)
    return Paragraph('<br/>'.join(out), CODE)


def box(ax, x, y, w, h, txt, fc, ec, size=7.4, color='#191919'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.0', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontproperties=FP, fontsize=size, color=color, linespacing=1.4)


def arr(ax, x1, y1, x2, y2, col='#888888', ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, color=col, lw=1, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}'))


def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(7.4, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis('off')
    steps = ['1 定义任务\n输入/输出/指标', '2 数据与切分\n按时间切', '3 基线\n日历曲线 / AR', '4 模型与训练\n损失 · 早停',
             '5 评估协议\n场景 · 分层', '6 对照与消融\n只改一处', '7 统计与复现\n种子 · CI · 存档']
    w = 12.4
    for k, s in enumerate(steps):
        x = 1 + k * 14; col = BLUE if k in (1, 4, 5) else '#999999'
        box(ax, x, 22, w, 11, s, '#ffffff', col, 7.2)
        if k: arr(ax, x - 1.6, 27.5, x - .1, 27.5)
    arr(ax, 15 + 5 * 14 - 8, 21.5, 1 + 3 * 14 + 6, 21.5, BLUE, '--', -.35)
    ax.text(50, 9.5, '只用验证集反复迭代（改模型、调超参数、选特征）', ha='center', fontproperties=FP, fontsize=7.4, color=BLUE)
    box(ax, 70, 1.5, 28, 6, '测试集：所有选择定下后只看一次', '#fdecea', RED, 7.2)
    ax.text(1, 2.8, '蓝框 = 决定结论是否可信的环节', fontproperties=FP, fontsize=6.8, color='#555555')
    fig.savefig(path, dpi=220, bbox_inches='tight'); plt.close(fig)


def fig_mask(path):
    rng = np.random.default_rng(3); n, T = 10, 96
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.5), gridspec_kw=dict(wspace=.12))
    clean = np.zeros((n, T)); donor = np.zeros((n, T))
    for i in rng.choice(n, 4, replace=False):
        for _ in range(rng.integers(1, 3)):
            a = rng.integers(0, T - 8); donor[i, a:a + rng.integers(2, 40)] = 1
    donor[7, 30:] = 1
    rand = donor.copy(); rand[rng.choice(n, 2, replace=False)] = 2
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(['#e8f1fc', RED, ORANGE])
    for ax, M, t in zip(axs, [clean, donor, rand], ['(a) 完整输入（25% 的 batch）', '(b) 真实断线供体掩码（训练供体）', '(c) 再随机整段丢弃部分检测器']):
        ax.imshow(M, aspect='auto', cmap=cm, vmin=0, vmax=2, interpolation='nearest')
        ax.set_title(t, fontproperties=FP, fontsize=7.6); ax.set_xticks([0, 47, 95]); ax.set_xticklabels(['t−95', 't−48', 't'], fontsize=6)
        ax.set_yticks([]); ax.set_xlabel('时间步（15 分钟）', fontproperties=FP, fontsize=6.5)
    axs[0].set_ylabel('检测器', fontproperties=FP, fontsize=7)
    fig.text(.5, -.12, '浅蓝 = 可用；红 = 真实断线模式（成段、集中在少数检测器）；橙 = 随机整段丢弃（模拟新/坏检测器和邻居缺失）。'
             '目标 y 始终是真实值，只在真实观测到的目标上计算损失。', ha='center', fontproperties=FP, fontsize=6.8, color='#444444')
    fig.savefig(path, dpi=220, bbox_inches='tight'); plt.close(fig)


def fig_project(path):
    fig, ax = plt.subplots(figsize=(7.4, 4.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')
    B = [(2, 50, 'GO-MO 原始 CSV\n+ OSM 路网', '#f3f3f3', '#999999'), (27, 50, '30 入库 → parquet\n31 匹配 → 有向图', '#ffffff', BLUE),
         (52, 50, '33 切片\nflow / occ / graph\n500 检测器 · 2024 H1', '#ffffff', BLUE), (77, 50, '107 缺失统计\n真实断线掩码库\n训练/测试供体不重叠', '#ffffff', RED),
         (77, 33, '109 掩码后重算\nSundial 缓存\nmtr0–2 / mte0–2', '#ffffff', RED), (52, 33, '108 训练\n每 batch 抽掩码\n验证用训练供体 0', '#ffffff', GREEN),
         (27, 33, '108 测试\nS0 / S1 / S2\n按断线时长分层', '#ffffff', GREEN), (2, 33, '111 汇总\n3 种子 均值±sd', '#ffffff', '#999999'),
         (2, 14, 'make_figures*.py\nbuild_*.py\n图表只读 json', '#f3f3f3', '#999999'), (30, 14, '110 / 115 线性数据消融（CPU）\n完整输入 / 真实断线\n同一切片、同一掩码库', '#ffffff', ORANGE)]
    for x, y, t, fc, ec in B: box(ax, x, y, 26 if x == 30 and y == 14 else 21, 9.5, t, fc, ec, 6.9)
    for a, b in [((23, 54.7), (27, 54.7)), ((48, 54.7), (52, 54.7)), ((73, 54.7), (77, 54.7)), ((87.5, 50), (87.5, 42.5)),
                 ((77, 37.7), (73, 37.7)), ((52, 37.7), (48, 37.7)), ((27, 37.7), (23, 37.7)), ((12.5, 33), (12.5, 23.5)),
                 ((62.5, 50), (62.5, 42.5)), ((30, 18.7), (23, 18.7))]:
        arr(ax, *a, *b)
    ax.text(2, 4, '红 = 缺失相关（防泄漏的关键）  绿 = 神经网络训练/测试  橙 = 线性消融  蓝 = 数据准备', fontproperties=FP, fontsize=6.8, color='#555555')
    fig.savefig(path, dpi=220, bbox_inches='tight'); plt.close(fig)


FIGS = {'pipeline': (fig_pipeline, '图 1  机器学习工程流水线。虚线：迭代只能在验证集上进行。', 165),
        'mask': (fig_mask, '图 2  掩码训练每个 batch 看到的三种输入（示意）。', 168),
        'fig11b': (None, '图 3  数据源消融：完整输入 vs 真实断线（fig11b，来自 results/115_data_ablation_missing_gomo.json）。', 172),
        'project': (fig_project, '图 4  本项目脚本流程（数字 = scripts/ 中的脚本编号）。', 165)}
story, buf = [], []
tmp = f'{EXP}/_guide_part.md'


def flush():
    if buf: open(tmp, 'w', encoding='utf-8').write('\n'.join(buf)); story.extend(md(tmp)); buf.clear()


lines = open(f'{EXP}/training_guide.md', encoding='utf-8').read().split('\n'); i = 0
while i < len(lines):
    L = lines[i]
    if L.strip().startswith('[[FIG:'):
        flush(); name = L.strip()[6:-2]; fn, cap, wmm = FIGS[name]; p = f'{TMPD}/{name}.png' if fn else f'{FIG}/fig11b_data_ablation_missing.png'
        if fn: fn(p)
        from reportlab.lib.utils import ImageReader
        iw, ih = ImageReader(p).getSize(); w_ = wmm * mm
        story += [KeepTogether([Image(p, w_, w_ * ih / iw), Paragraph(latwrap(cap), S['cap'])]), Spacer(1, 4)]; i += 1; continue
    if L.startswith('```'):
        flush(); j = i + 1
        while j < len(lines) and not lines[j].startswith('```'): j += 1
        story.append(code_par(lines[i + 1:j])); i = j + 1; continue
    buf.append(L); i += 1
flush(); os.remove(tmp)

toc = [l[2:] for l in lines if l.startswith('# ')]
title = [Spacer(1, 45 * mm), Paragraph(latwrap('掩码训练、消融实验与模型训练测试'), S['title']),
         Paragraph(latwrap('写给新手的机器学习工程讲义：以 GO-MO 缺失输入交通预测项目为例'), S['sub']), Spacer(1, 18 * mm)]
title += [Paragraph(latwrap(t), S['toc']) for t in toc]
title += [Spacer(1, 15 * mm), Paragraph(latwrap(f'生成日期 {datetime.date.today():%Y-%m-%d}'), S['sub']), PageBreak()]


def on_pg(c, doc):
    c.saveState(); c.setFont('CJK', 7.5); c.setFillColor(INK2)
    if doc.page > 1:
        c.drawString(18 * mm, 10 * mm, '掩码训练、消融与训练测试讲义'); c.setFont('LAT', 7.5); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f'{doc.page}')
        c.setStrokeColor(RULE); c.setLineWidth(.4); c.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    c.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title='掩码训练、消融实验与模型训练测试', author='')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')], onPage=on_pg)])
doc.build(title + story); print('wrote', OUT)
