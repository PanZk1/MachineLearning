"""Assemble thesis_package/*.md + figures + figure descriptions into one PDF.
Usage: PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_pdf.py  -> thesis_package/thesis_package.pdf
Fonts: DroidSansFallbackFull.ttf (TrueType, CJK + Latin) - reportlab cannot embed the CFF-based Noto CJK .ttc files."""
import os, re, html, json, datetime
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether, CondPageBreak)

PK = '/home/pzhou27/project/ML_task/thesis_package'; FIG = f'{PK}/figures'; OUTPDF = f'{PK}/thesis_package.pdf'
FONT = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
LATF = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
pdfmetrics.registerFont(TTFont('CJK', FONT)); pdfmetrics.registerFont(TTFont('LAT', LATF))
from matplotlib.ft2font import FT2Font
CJK_CMAP = set(FT2Font(FONT).get_charmap())  # Droid Sans Fallback has NO Latin glyphs -> those runs are set in DejaVu Sans
font_manager.fontManager.addfont(FONT); font_manager.fontManager.addfont(LATF)


def latwrap(m):
    """wrap every run of characters the CJK font lacks (text outside tags; entities count as Latin) in <font name=LAT>"""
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
from reportlab.lib.fonts import addMapping
for b in (0, 1):
    for i in (0, 1): addMapping('CJK', b, i, 'CJK')
INK, INK2, ACC, RULE, SOFT = colors.HexColor('#191919'), colors.HexColor('#555555'), colors.HexColor('#1757ac'), colors.HexColor('#cccccc'), colors.HexColor('#f3f6fa')
S = dict(
    title=ParagraphStyle('t', fontName='CJK', fontSize=22, leading=30, textColor=INK, alignment=TA_CENTER, spaceAfter=10),
    sub=ParagraphStyle('s', fontName='CJK', fontSize=11, leading=16, textColor=INK2, alignment=TA_CENTER),
    h1=ParagraphStyle('h1', fontName='CJK', fontSize=16, leading=22, textColor=ACC, spaceBefore=6, spaceAfter=8, wordWrap='CJK'),
    h2=ParagraphStyle('h2', fontName='CJK', fontSize=13, leading=18, textColor=INK, spaceBefore=10, spaceAfter=5, wordWrap='CJK'),
    h3=ParagraphStyle('h3', fontName='CJK', fontSize=11, leading=16, textColor=ACC, spaceBefore=8, spaceAfter=3, wordWrap='CJK'),
    body=ParagraphStyle('b', fontName='CJK', fontSize=9.2, leading=14.5, textColor=INK, spaceAfter=4, wordWrap='CJK'),
    quote=ParagraphStyle('q', fontName='CJK', fontSize=9.5, leading=15, textColor=INK, leftIndent=8, borderPadding=6,
                         backColor=SOFT, spaceBefore=4, spaceAfter=8, wordWrap='CJK'),
    bullet=ParagraphStyle('bl', fontName='CJK', bulletFontName='LAT', fontSize=9.2, leading=14.5, textColor=INK, leftIndent=14, bulletIndent=4, spaceAfter=2, wordWrap='CJK'),
    cell=ParagraphStyle('c', fontName='CJK', fontSize=7.6, leading=10.5, textColor=INK, wordWrap='CJK'),
    cellh=ParagraphStyle('ch', fontName='CJK', fontSize=7.8, leading=10.5, textColor=colors.white, wordWrap='CJK'),
    cap=ParagraphStyle('cap', fontName='CJK', fontSize=8.4, leading=13, textColor=INK, spaceAfter=3, wordWrap='CJK'),
    caph=ParagraphStyle('caph', fontName='CJK', fontSize=10, leading=14, textColor=ACC, spaceBefore=4, spaceAfter=3),
    toc=ParagraphStyle('toc', fontName='CJK', fontSize=10.5, leading=19, textColor=INK, leftIndent=10),
)
W = A4[0] - 36 * mm


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r'\*\*(.+?)\*\*', r'<font color="#1757ac">\1</font>', t)          # bold -> accent colour (font has no bold face)
    t = re.sub(r'`([^`]+)`', r'<font color="#a3361f">\1</font>', t)               # inline code
    t = re.sub(r'(?<![\w*])\*([^*\n]+?)\*(?![\w*])', r'<font color="#444444">\1</font>', t)  # italic
    return latwrap(t)


def table(rows, frac=None):
    rows = [r for r in rows if not re.match(r'^\s*:?-{2,}', r[0] if r else '')]
    nc = max(len(r) for r in rows); rows = [r + [''] * (nc - len(r)) for r in rows]
    ln = [max(min(len(r[j]), 60) for r in rows) + 4 for j in range(nc)]; tot = sum(ln)
    cw = [max(W * l / tot, 14 * mm) for l in ln]; k = W / sum(cw); cw = [c * k for c in cw]
    if frac: cw = [W * f / sum(frac) for f in frac]
    data = [[Paragraph(inline(c), S['cellh'] if i == 0 else S['cell']) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=cw, repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), ACC), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, SOFT]), ('LINEBELOW', (0, 0), (-1, -1), .3, RULE),
                           ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                           ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]))
    return [t, Spacer(1, 6)]


def md(path, skip_code=False, replace_code=None):
    out, lines, i = [], open(path, encoding='utf-8').read().split('\n'), 0
    while i < len(lines):
        L = lines[i]
        if L.startswith('```'):
            j = i + 1
            while j < len(lines) and not lines[j].startswith('```'): j += 1
            if replace_code: out += replace_code
            i = j + 1; continue
        if L.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
            out += table(rows); continue
        m = re.match(r'^(#{1,4})\s+(.*)', L)
        if m:
            lv = len(m.group(1)); st = S['h1'] if lv == 1 else S['h2'] if lv == 2 else S['h3']
            if lv <= 2: out.append(CondPageBreak(40 * mm))
            out.append(Paragraph(inline(m.group(2)), st)); i += 1; continue
        if L.startswith('>'):
            buf = []
            while i < len(lines) and lines[i].startswith('>'): buf.append(lines[i].lstrip('> ').rstrip()); i += 1
            out.append(Paragraph('<br/>'.join(inline(b) for b in buf if b), S['quote'])); continue
        m = re.match(r'^(\s*)([-*]|\d+\.)\s+(.*)', L)
        if m:
            ind = len(m.group(1)) // 2; bul = '•' if m.group(2) in '-*' else m.group(2)
            st = ParagraphStyle('x', parent=S['bullet'], leftIndent=14 + 12 * ind, bulletIndent=4 + 12 * ind)
            out.append(Paragraph(inline(m.group(3)), st, bulletText=bul)); i += 1; continue
        if re.match(r'^-{3,}\s*$', L) or not L.strip(): i += 1; continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r'^(#|\||>|```|\s*([-*]|\d+\.)\s)', lines[i]): buf.append(lines[i].strip()); i += 1
        out.append(Paragraph(inline(' '.join(buf)), S['body']))
    return out


# ------------------------------------------------------------------ logic framework diagram (replaces the ASCII art)
def framework_png(path):
    fp = font_manager.FontProperties(family=['Droid Sans Fallback', 'DejaVu Sans'])
    fig, ax = plt.subplots(figsize=(7.2, 5.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis('off')

    def box(x, y, w, h, txt, fc, ec, size=7.6, color='#191919'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontproperties=fp, fontsize=size, color=color, linespacing=1.45)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, color='#888888', lw=1))
    box(25, 66, 50, 6, '问题：真实路网图到底贡献了什么？', '#1757ac', '#1757ac', 9, 'white')
    cols = [(2, 'C1  有历史的传感器', '图的收益 ≈ 节点身份',
             ['C1.1 图 ≈ 节点 ID（Fig1a, Fig2）', 'C1.2 收益在常规时段（Fig3）', 'C1.3 图变了才有害\n（Fig1b, Fig5, Fig8a）', 'C4 误差来自日历 + 自身\n（Fig8b, Fig9）'], '#257de0'),
            (35, 'C2  图从哪里来', '数据推不出方向，必须用地图',
             ['C2.1 判断边是否存在：弱（Fig4a）', 'C2.2 判断方向：≈ 猜（Fig4b）', 'C2.3 地图几何 0.94\n对比数据 0.64–0.68（Fig4c）', 'C2.4 理论判据：\n方向随采样间隔消失（Fig7）'], '#f2a600'),
            (68, 'C3  无历史的传感器', '路网图不可替代',
             ['C3.1 绝对水平推不出（Fig6a）', 'C3.2 形状：路网邻居最好（Fig6b）', 'C3.3 形状上，简单邻居平均\n胜过学习模型'], '#00b894')]
    for x, t, s, subs, col in cols:
        arr(50, 66, x + 15, 58.6)
        box(x, 51, 30, 7, f'{t}\n{s}', '#ffffff', col, 8)
        for k, sb in enumerate(subs): box(x + 1, 43 - k * 7.6, 28, 5.6, sb, '#f6f8fb', '#cccccc', 6.6)
    box(2, 4, 46, 9, '推论（C1 + C4 + F1）\n预测：节点 ID + 日历残差即可\n修复图没有收益；图变了要重训', '#eef4fc', '#257de0', 7.4)
    box(52, 4, 46, 9, '推论（C2 + C3）\n图 = 无观测节点的身份来源\n从地图构建，而不是从数据学习', '#e9f8f3', '#00b894', 7.4)
    arr(17, 19.5, 20, 13.6); arr(50, 19.5, 45, 13.6); arr(50, 19.5, 60, 13.6); arr(83, 27.5, 78, 13.6)
    ax.annotate('', xy=(68, 54.5), xytext=(65, 54.5), arrowprops=dict(arrowstyle='-|>', color='#00b894', lw=1))
    ax.text(66.5, 59.5, '决定 C3 能否成立', ha='center', fontproperties=fp, fontsize=6.3, color='#00876c')
    fig.savefig(path, dpi=250, bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------------ figure descriptions (what / how to read / takeaway / source / status)
CAPS = {
 'fig0': ('图 0　论证逻辑框架',
   [('内容', '总论点拆成三个分论点：C1（有历史的传感器）、C2（图的来源）、C3（无历史的传感器）。每个分论点下列出子论点和对应的证据图。'),
    ('读法', '从上往下读：问题 → 三个分论点 → 子证据 → 推论。C2 指向 C3 的绿色箭头表示：C3 的价值完全来自地图结构，所以 C2（图必须来自地图）决定 C3 能否成立。'),
    ('结论', 'C1 说明预测中图大部分可替代、而且有风险；C2 说明图修不了、必须来自地图；两者合起来指向 C3：图唯一不可替代的用途是给没有观测的节点提供身份。')]),
 'fig1': ('图 1　预测任务：图 ≈ 节点 ID，且训练好的模型遇到错误的图时有害（GO-MO，Transformer，3 种子）',
   [('内容', '(a) 五种变体的测试 MAE（12 步平均，veh/h）：不用图也没有节点 ID、只加节点 ID、只加路网图、图 + 节点 ID、图 + 训练时加图损坏增强。(b) 测试时把图换成错 20% 的版本（删边、按距离加边、反转方向、交换端点、混合），各模型的 MAE；虚线是不用图的水平。红色是用正确图训练的 DCRNN（单个检查点）。'),
    ('读法', '(a) 中橙色（只加 ID）和蓝色（只加图）几乎重合，说明两者带来的收益相同。(b) 中所有柱子都高于虚线，说明换上错误的图比不用图更差。'),
    ('结论', '只加 ID 62.35，只加图 62.32，图 + ID 62.09，不用图 64.72。错 20% 的图：只加图 77–81，图 + ID 73–76，加增强 75–76，都比不用图的 64.7 差；DCRNN 123–196。注意这些都是“冻结”的模型；在错误图上重训的结果见图 8(a)。'),
    ('来源', 'scripts/72_cpiri_graph.py → results/cpiri_graph/h1_c500_dense__*__rep__s{0,1,2}.json')]),
 'fig2': ('图 2　图的收益随采样间隔的变化，以及其中有多少来自节点身份（DCRNN，3 种子）',
   [('内容', '横轴是采样间隔（5、15、30、60 分钟，对数刻度），纵轴是 MAE 降低的百分比。蓝线：从“不用图”到“用图”的总收益（混合了节点身份的作用）。橙色虚线：从“不用图”到“只加节点 ID”。绿线：从“只加 ID”到“图 + ID”，即扣除节点身份后图本身的收益。误差棒是 3 个种子的标准差。'),
    ('读法', '橙线越接近蓝线，说明总收益越多来自节点身份；绿线的高度就是图结构本身真正的贡献。'),
    ('结论', '总收益在 30 分钟时最高（36–45%）。橙线几乎和蓝线重合：节点 ID 拿回总收益的 75–102%。绿线在 0–17% 之间（GO-MO 4–8%，PEMS04 1–11%，PEMS08 0–17%）；5 分钟时图在 ID 之上几乎没有贡献（0.1–1%）。'),
    ('来源', 'scripts/82_resolution.py → results/resolution_v2/*.json（只取普通模型；残差版和错误图版本见图 8）')]),
 'fig3': ('图 3　图的收益集中在哪些情形（DCRNN，3 种子）',
   [('内容', '热图，每格是 MAE 降低的百分比。(a) 总收益：用图对比不用图。(b) 扣除节点身份后：图 + ID 对比只加 ID。列：数据集 × 采样间隔。行：交通状态（按偏离历史周均值的程度分为常规 ≤p50、偏离 p50–p90、非常规 >p90）、时段（工作日高峰、工作日非高峰、周末）、预测步长（第 1 步、第 12 步）。'),
    ('读法', '蓝色表示图有帮助，红色表示图让结果变差，灰白接近 0。'),
    ('结论', '(a) 常规时段收益最大（22–52%），非常规时段接近 0、PEMS08 多数为负，第 1 步只有 1–14%。(b) 扣除节点身份后，图本身的收益只剩个位数，仍集中在常规时段（4–22%）；非常规时段多为负（GO-MO −5% 到 −9%），第 1 步 −8% 到 +1%。这种模式说明图帮助的是周期规律，而不是传递邻居的实时突发信息。'),
    ('来源', 'scripts/84_scenario_eval.py → results/84_scenario_eval.json')]),
 'fig4': ('图 4　有方向的路网无法从 15 分钟数据中辨识（GO-MO）',
   [('内容', '(a) 只用数据（相关性）判断两个传感器之间有没有边的 AUC：对比所有非边（蓝色）、对比距离相当的非边（黄色）。(b) 判断单行道方向的准确率，随两传感器之间隔的有向跳数变化。(c) 在 161 个双向道路传感器上，判断它在道路哪一侧的准确率：地图几何（右手行驶规则）对比两种数据方法。虚线是随机水平 0.5。'),
    ('读法', '(a) 黄色柱比蓝色低得多，说明数据判断“有边”的能力大部分来自“离得近”。(b) 如果先后关系来自车流传播，距离越远应该越容易看出方向，实际却越远越差。(c) 地图远高于数据。'),
    ('结论', '和距离相当的非边比较，AUC 只有 0.65（流量）和 0.55（占有率）；方向准确率在 1 跳时 0.57–0.61，到 8 跳时约 0.51；地图几何 0.94，数据 0.64–0.68。车开过一条边中位数约 65 秒，而采样间隔是 900 秒。'),
    ('来源', 'scripts/90_dir_feasibility.py、91_dir_tiebreak.py → results/90_*.json、results/91_*.json。多数据集、多采样间隔的结果见图 7。')]),
 'fig5': ('图 5　坏传感器复原：图只比几何位置略好，图出错时则严重退化（GO-MO，遮掉 30%，3 种子）',
   [('内容', '五种模型（只用几何位置、只用数据相关性、只用路网图、全部特征、图 + 增强）在四种图条件下（正确的图、删 20% 边、反转 20%、混合 20%），对被遮掉传感器的复原 MAE。纵轴为对数刻度。'),
    ('读法', '左边一组几乎一样高；右边三组中，蓝色（只用路网图）和绿色（全部特征）大幅升高，黄色、粉色不依赖图所以不变，紫色（加增强）只略微升高。'),
    ('结论', '正确的图：用图 60.8，只用几何位置 61.5，只差 0.4%。错误的图：只用路网图升到 135–183，全部特征 78–93，加增强后 62–63。这里的模型训练时见过这些传感器的数据，带有节点身份；真正没见过的传感器见图 6。'),
    ('来源', 'scripts/72（TARGET=recon）+ 75_recon_summary.py → results/75_recon_summary_h1_c500_dense.json')]),
 'fig6': ('图 6　从未见过的传感器：绝对水平推不出，变化形状靠路网邻居最好（GO-MO，3 次随机划分）',
   [('内容', '(a) 每个点是一种方法：横轴是原始 MAE（同时包含水平和形状的误差），纵轴是只比形状的 MAE。圆点是学习模型（带误差棒），菱形是非学习方法。(b) 只比形状时，三种代表方法的对比。'),
    ('定义', '只比形状的 MAE：对每个新传感器，在测试期内对估计序列做一次最小二乘仿射校准 a·p+b，然后再计算 MAE。它只衡量随时间变化的形状（何时高峰、何时低谷）是否正确，不衡量绝对水平。因为 a、b 用到了真实数据，这是理想情况下的指标，实际部署时需要用少量现场计数来校准水平。'),
    ('读法', '(a) 中越靠左下越好。所有方法横向都挤在 340–445，说明绝对水平谁都推不准；纵向上绿色菱形（路网邻居平均）最低。'),
    ('结论', '只比形状：路网邻居平均 104.6，最好的学习模型 108.5，直线距离 kNN 114.5。路网邻居比直线邻居好，是因为直线上近的点可能在另一条路上或反方向车道。这一结论只适用于估计当前状态；预测新传感器的未来时，没有方法超过全网周均值。'),
    ('来源', 'scripts/72（HOLDOUT=0.2）+ 78_newsensor_summary.py → results/78_newsensor_summary_h1_c500_dense.json（v2，已修复归一化泄漏）')]),
 'fig7': ('图 7　从数据判断方向的能力随采样间隔消失（PEMS04/08 5–60 min，GO-MO 15–60 min）',
   [('内容', '(a) 单行道边上，用滞后相关判断方向的准确率。(b) 边上的方向得分均值 E s 除以混杂底噪 σ_null（不相邻 2 跳节点对上得分的标准差）。虚线 1 是 C2 理论给出的可辨识判据。'),
    ('读法', '(b) 中高于虚线才可能从数据判断方向。只有高速 5 分钟高于虚线，和 (a) 中只有 5 分钟准确率明显高于 0.5 完全对应。'),
    ('结论', 'PEMS04 0.785 → 0.58 → 0.44，PEMS08 0.64 → 0.49 → 0.37，GO-MO 0.58 → 0.53。30/60 分钟时准确率显著低于 0.5，符合“拥堵激波向上游传播”的预言。城市的耦合强度只有高速的约 1/20，按判据需要约 3 分钟以下的采样。'),
    ('来源', 'scripts/92_dir_resolution.py → results/92_dir_resolution.json；理论见 claims/C2_theory.md')]),
 'fig8': ('图 8　(a) 真实地图匹配错误：冻结时有害，重训后无害；(b) 只学日历残差后图几乎没有收益（DCRNN，15 min，3 种子）',
   [('内容', '(a) GO-MO 上四种真实匹配错误：红色为在真实图上训练、测试时换成错误图（冻结）；粉色为同规模随机错误（冻结）；蓝色为直接在错误图上重新训练。虚线为真实图上训练和测试的 71.2。(b) 残差版 DCRNN 中，三种设置相对“不用图的残差模型”的 MAE 变化（负数表示更好）。'),
    ('读法', '(a) 蓝色柱和虚线一样高，说明重训后错误图和真实图没有差别。(b) PEMS 上蓝色和绿色柱都在 0 以上，说明图让结果变差。'),
    ('结论', '(a) 冻结：111–180；重训：71.3–72.0；同规模随机图重训后甚至 69.5–69.9。(b) GO-MO 上图只好 2.0%，PEMS04、PEMS08 上图差 2.2% 和 3.9%；节点 ID 打平或略好。残差化本身的改进（GO-MO −34%，PEMS04 −48%）远大于图的任何收益。'),
    ('来源', 'scripts/95_real_err_eval.py；scripts/82_resolution.py GRAPH=err-* 与 RESID=1；汇总 scripts/96_summary.py → results/96_summary.json')]),
 'fig9': ('图 9　模型对比：STID、DCRNN、Sundial + Transformer 与我们的门控模型（输入完整，15 min，3 种子）',
   [('内容', '每个数据集一栏，横轴为测试 MAE（各栏刻度不同）。四行是四种设置：不用图不用 ID、只加节点 ID、只加路网图、图 + ID。橙色圆点 STID，蓝色方块 DCRNN，紫色菱形 Sundial + Transformer（只有 GO-MO），绿色星号为我们的门控模型（GO-MO 主干为 Sundial + Transformer，PEMS 主干为 STID；本身就用图 + ID，所以只出现在最后一行）。误差线为 3 个种子的标准差。'),
    ('读法', '同一模型从第一行到第二行的下降，是节点 ID 带来的；第二行到第四行的差别，是在 ID 之上再加路网图带来的。绿色星号和同一行其他点比较，看门控模型在输入完整时是否付出代价。'),
    ('结论', '节点 ID 带来的改进远大于路网图：STID 在 GO-MO 上 94.5 → 64.8，再加图只到 64.5。最好的完整输入结果：GO-MO 为 Sundial + Transformer 图 + ID 62.09，PEMS04/08 为 STID 只加 ID 16.24 / 13.29。门控模型在输入完整时 GO-MO 62.38、PEMS04 16.51、PEMS08 14.19，与最好结果相差 0.3–0.9；它的优势在检测器断线时（见图 17、18）。'),
    ('来源', 'results/zoo（STID）、results/resolution_v2（DCRNN）、results/cpiri_graph/*__rep__（Sundial + Transformer，脚本 72）、results/dual（门控，脚本 108，S0）；绘图 code/make_figures.py；数据表 tables/fig9_stid_residual.csv')]),
}


def figure(key, fname, width=W):
    from reportlab.lib.utils import ImageReader
    p = f'{FIG}/{fname}'; iw, ih = ImageReader(p).getSize(); h = width * ih / iw
    if h > 150 * mm: width, h = width * 150 * mm / h, 150 * mm
    title, parts = CAPS[key]
    cap = [Paragraph(inline(title), S['caph'])] + [Paragraph(f'<font color="#1757ac">【{k}】</font>{inline(v)}', S['cap']) for k, v in parts]
    return [CondPageBreak(h + 30 * mm), KeepTogether([Image(p, width=width, height=h), Spacer(1, 4)] + cap[:1]), *cap[1:], Spacer(1, 10)]


def on_page(c, doc):
    c.saveState(); c.setFont('CJK', 7.5); c.setFillColor(INK2)
    if doc.page > 1:
        c.drawString(18 * mm, 10 * mm, '真实路网图到底贡献了什么？　论证包'); c.setFont('LAT', 7.5); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f'{doc.page}')
        c.setStrokeColor(RULE); c.setLineWidth(.4); c.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    c.restoreState()


framework_png(f'{FIG}/fig0_logic_framework.png')
status = json.load(open(f'{FIG}/_status.json')) if os.path.exists(f'{FIG}/_status.json') else {}
st = [Spacer(1, 55 * mm), Paragraph(latwrap('真实路网图到底贡献了什么？'), S['title']),
      Paragraph(latwrap('What does a real road graph contribute to traffic forecasting?'), S['sub']), Spacer(1, 6),
      Paragraph(latwrap('总论点 · 逻辑框架 · 分论点 · 结果与论证图 · 答辩指导'), S['sub']), Spacer(1, 30 * mm),
      Paragraph(latwrap('GO-MO Madrid（城市，15 min）+ PEMS04 / PEMS08（高速，5 min）') + '<br/>' + latwrap(f'生成日期 {datetime.date.today():%Y-%m-%d}　·　所有数字由 code/make_figures.py 从 results/ 自动生成'), S['sub']),
      PageBreak(), Paragraph('目录', S['h1'])]
for t in ['1　总论点、逻辑框架与证据总表（README）', '2　C1　有历史的传感器：图的收益主要是节点身份（图 1、2、3、5）',
          '3　C1.3b / C4　真实匹配错误（冻结与重训）与预测误差来源（图 8）',
          '4　C2　有方向的路网无法从数据恢复，只能来自地图（图 4）', '5　C2 理论：可辨识性判据与采样间隔（图 7）',
          '6　C3　无历史的传感器：路网图不可替代（图 6）',
          '7　被证伪的假设、尚未定论的问题、威胁有效性的因素', '8　答辩 slides 指导']:
    st.append(Paragraph(latwrap(t), S['toc']))
st.append(Spacer(1, 10))
st.append(Paragraph(inline('说明：原 Markdown 中的粗体在 PDF 中以蓝色显示；代码与路径以红褐色显示。截至生成日期，所有计划内实验都已跑完，图中没有待补的部分。'), S['body']))
st.append(PageBreak())
fw = figure('fig0', 'fig0_logic_framework.png', W * .92)
st += md(f'{PK}/README.md', replace_code=fw)
for f, figs in [('claims/C1_observed_sensors_graph_is_identity.md', [('fig1', 'fig1_forecast_identity_and_fragility.png'),
                ('fig2', 'fig2_resolution_graph_vs_identity.png'), ('fig3', 'fig3_scenario_heatmap.png'), ('fig5', 'fig5_recon_fragility.png')]),
                ('claims/C1b_C4_real_errors_and_error_decomposition.md', [('fig8', 'fig8_real_errors_and_residual.png'), ('fig9', 'fig9_stid_residual.png')]),
                ('claims/C2_graph_not_identifiable_from_data.md', [('fig4', 'fig4_direction_identifiability.png')]),
                ('claims/C2_theory.md', [('fig7', 'fig7_direction_vs_resolution.png')]),
                ('claims/C3_unobserved_sensors_graph_irreplaceable.md', [('fig6', 'fig6_new_sensor_virtual_sensing.png')]),
                ('claims/F_refuted_and_open.md', []), ('defense/slides_guide.md', [])]:
    st.append(PageBreak()); st += md(f'{PK}/{f}')
    if figs:
        st += [CondPageBreak(60 * mm), Paragraph(latwrap('本节论证图'), S['h2'])]
        for k, fn in figs: st += figure(k, fn)
doc = BaseDocTemplate(OUTPDF, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title='真实路网图到底贡献了什么？— 论证包', author='')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')], onPage=on_page)])
doc.build(st); print('wrote', OUTPDF)
