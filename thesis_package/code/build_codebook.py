"""Build the code book PDF: thesis_package/explainer/codebook.md (module-by-module explanation) + the full source of
every documented script read live from scripts/ (with line numbers) -> thesis_package/explainer/codebook.pdf
Usage: PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_codebook.py"""
import os, datetime
PKC = os.path.dirname(os.path.abspath(__file__))
src = open(f'{PKC}/build_pdf.py', encoding='utf-8').read()
exec(src[:src.index('# ------------------------------------------------------------------ logic framework diagram')])  # fonts, styles, md(), table()
from reportlab.platypus import Preformatted
P = '/home/pzhou27/project/ML_task'; EXP = f'{PK}/explainer'; OUT = f'{EXP}/codebook.pdf'
pdfmetrics.registerFont(TTFont('MONO', '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'))
CODE = ParagraphStyle('code', fontName='MONO', fontSize=6.1, leading=7.3, textColor=INK, backColor=SOFT, borderPadding=3)
WRAP = 122  # characters per printed line (incl. the 5-char line-number gutter)

FILES = [  # (section title, path relative to project, one-line role)
    ('2.1', 'scripts/gomo_common.py', '读取 OSM 路网和检测器表'),
    ('2.2', 'scripts/gomo_graph.py', '沿真实道路建有向图（首次命中收缩）'),
    ('2.3', 'scripts/gomo_calendar.py', '日历特征'),
    ('2.4', 'scripts/stdata.py', '预测实验的统一数据协议'),
    ('2.5', 'scripts/dcrnn.py', 'DCRNN 模型'),
    ('2.6', 'scripts/gomo_corrupt.py', '图的人工损坏'),
    ('3.1', 'scripts/30_gomo_ingest.py', 'CSV → Parquet + 质量表'),
    ('3.2', 'scripts/31_gomo_match.py', '检测器 → 有向路段'),
    ('3.3', 'scripts/33_gomo_slice.py', '选检测器、建图、截时间段'),
    ('3.4', 'scripts/70_sundial_cache.py', '基础模型特征缓存'),
    ('4.1', 'scripts/72_cpiri_graph.py', '带图结构的 Transformer（C1、C3）'),
    ('4.2', 'scripts/82_resolution.py', 'DCRNN × 采样间隔 × 图 / 节点 ID'),
    ('4.3', 'scripts/85_model_zoo.py', 'GWNet / STID 模型库'),
    ('4.4', 'scripts/90_dir_feasibility.py', '能否从数据推出道路方向'),
    ('4.5', 'scripts/97_residual_decomp.py', '误差来源的线性分解'),
    ('4.6', 'scripts/104_c3_prior.py', '新检测器的水平 × 形状分解'),
    ('5.1', 'scripts/107_missing_stats.py', '真实断线统计 + 掩码库'),
    ('5.2', 'scripts/109_masked_cache.py', '按掩码重算 Sundial 特征'),
    ('5.3', 'scripts/108_dual_gate.py', '双路径门控模型（核心）'),
    ('5.4', 'scripts/111_dual_summary.py', '汇总和配对比较'),
    ('5.5', 'scripts/112_density_strata.py', '邻居密度实验'),
    ('5.6', 'scripts/113_pems_summary.py', '5 分钟 vs 15 分钟（PEMS）'),
    ('5.7', 'scripts/110_data_ablation.py', '什么数据提升最快'),
    ('启动', 'slurm/108_dual.sh', '108 的集群启动脚本'),
    ('启动', 'slurm/109_mcache.sh', '109 的集群启动脚本'),
    ('启动', 'slurm/9x_cpu.sh', '通用 CPU 启动脚本'),
    ('6', 'thesis_package/code/make_figures_v3.py', '图 10、图 11'),
]


def listing(path):
    out = []
    for i, line in enumerate(open(f'{P}/{path}', encoding='utf-8').read().rstrip('\n').split('\n'), 1):
        line = line.replace('\t', '    '); first = True
        while True:
            room = WRAP - 5
            out.append((f'{i:4d} ' if first else '   ↪ ') + line[:room]); line = line[room:]; first = False
            if not line: break
    return out


def code_story():
    st = []
    for sec, path, role in FILES:
        n = sum(1 for _ in open(f'{P}/{path}', encoding='utf-8'))
        st += [CondPageBreak(30 * mm), Paragraph(latwrap(f'{sec}　{path}　—　{role}（{n} 行）'), S['h3'])]
        L = listing(path)
        for k in range(0, len(L), 60):  # chunks so long files can break across pages
            st.append(Preformatted('\n'.join(L[k:k + 60]), CODE))
        st.append(Spacer(1, 6))
    return st


lines = open(f'{EXP}/codebook.md', encoding='utf-8').read().split('\n'); story, buf = [], []
tmp = f'{EXP}/_part.md'


def flush():
    if buf: open(tmp, 'w', encoding='utf-8').write('\n'.join(buf)); story.extend(md(tmp)); buf.clear()


for L_ in lines:
    if L_.strip() == '[[CODE]]': flush(); story.extend(code_story())
    else: buf.append(L_)
flush(); os.remove(tmp)
title = [Spacer(1, 50 * mm), Paragraph(latwrap('代码体系讲解'), S['title']),
         Paragraph(latwrap('从原始数据到论文图表：每个模块的作用、输入输出、计算过程与完整源码'), S['sub']), Spacer(1, 25 * mm),
         Paragraph(latwrap(f'GO-MO 马德里 · 生成日期 {datetime.date.today():%Y-%m-%d} · 源码由 scripts/ 实时读取'), S['sub']), PageBreak()]


def on_pg(c, doc):
    c.saveState(); c.setFont('CJK', 7.5); c.setFillColor(INK2)
    if doc.page > 1:
        c.drawString(18 * mm, 10 * mm, '代码体系讲解'); c.setFont('LAT', 7.5); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f'{doc.page}')
        c.setStrokeColor(RULE); c.setLineWidth(.4); c.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    c.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm, title='代码体系讲解', author='')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')], onPage=on_pg)])
doc.build(title + story); print('wrote', OUT)
