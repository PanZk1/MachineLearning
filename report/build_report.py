"""Build the full project report (Chinese) as a PDF: report/WaveAudit_Project_Report.pdf.
All numbers below are copied from results/*.csv, results/*.json and logs/*.log (see EXPLORATION_LOG.md);
the in-progress precision table is parsed live from logs/23_precision_light.log. Usage: python report/build_report.py"""
import os, re, ast, glob, datetime
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether, Preformatted, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = '/Users/pz/projects/MachineLearning/Project'; os.chdir(ROOT)
pdfmetrics.registerFont(TTFont('Body', '/System/Library/Fonts/STHeiti Light.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('Bold', '/System/Library/Fonts/STHeiti Medium.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('Uni', '/Library/Fonts/Arial Unicode.ttf'))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Bold', italic='Body', boldItalic='Bold')

INK, MUTED, BLUE, ORANGE, RULE, SOFT = (colors.HexColor(c) for c in ['#14213D', '#5A6474', '#2B59C3', '#B5651D', '#DCDDD5', '#F3F4F0'])
ss = {
    'title': ParagraphStyle('title', fontName='Bold', fontSize=24, leading=32, textColor=INK, alignment=TA_CENTER),
    'subtitle': ParagraphStyle('subtitle', fontName='Body', fontSize=13, leading=20, textColor=MUTED, alignment=TA_CENTER),
    'h1': ParagraphStyle('h1', fontName='Bold', fontSize=17, leading=24, textColor=INK, spaceBefore=6, spaceAfter=8),
    'h2': ParagraphStyle('h2', fontName='Bold', fontSize=12.5, leading=18, textColor=BLUE, spaceBefore=8, spaceAfter=4),
    'body': ParagraphStyle('body', fontName='Body', fontSize=9.6, leading=15.5, textColor=INK, spaceAfter=4),
    'bullet': ParagraphStyle('bullet', fontName='Body', fontSize=9.6, leading=15, textColor=INK, leftIndent=12, bulletIndent=2, spaceAfter=1.5),
    'cell': ParagraphStyle('cell', fontName='Body', fontSize=8.3, leading=11.5, textColor=INK),
    'cellb': ParagraphStyle('cellb', fontName='Bold', fontSize=8.3, leading=11.5, textColor=INK),
    'cap': ParagraphStyle('cap', fontName='Body', fontSize=8.3, leading=12, textColor=MUTED, spaceAfter=8),
    'code': ParagraphStyle('code', fontName='Courier', fontSize=7.1, leading=9.2, textColor=INK),
    'note': ParagraphStyle('note', fontName='Body', fontSize=9.2, leading=14.5, textColor=INK, backColor=colors.HexColor('#FBF1E6'),
                           borderPadding=(6, 8, 6, 8), spaceBefore=4, spaceAfter=10),
    'key': ParagraphStyle('key', fontName='Body', fontSize=9.4, leading=15, textColor=INK, backColor=colors.HexColor('#E9EEF8'),
                          borderPadding=(6, 8, 6, 8), spaceBefore=4, spaceAfter=10),
}
W = A4[0] - 2 * 20 * mm


def esc(s): return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
def P(t, st='body'): return Paragraph(t, ss[st])
def bullets(items): return [Paragraph(t, ss['bullet'], bulletText='•') for t in items]


def table(rows, widths, head=True, hl=None):
    data = [[c if not isinstance(c, str) else Paragraph(c, ss['cellb' if (head and i == 0) else 'cell']) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if head else 0)
    st = [('GRID', (0, 0), (-1, -1), 0.4, RULE), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
          ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3), ('LEFTPADDING', (0, 0), (-1, -1), 4)]
    if head: st.append(('BACKGROUND', (0, 0), (-1, 0), SOFT))
    for r in (hl or []): st.append(('BACKGROUND', (0, r), (-1, r), colors.HexColor('#E9EEF8')))
    t.setStyle(TableStyle(st)); return t


def code(text, title=None):
    out = []
    if title: out.append(P(f'<font color="#5A6474">{esc(title)}</font>', 'cap'))
    pre = Preformatted(text.rstrip('\n'), ss['code'], maxLineLength=104, newLineChars='')
    t = Table([[pre]], colWidths=[W]); t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F6F7F9')),
                                                              ('BOX', (0, 0), (-1, -1), 0.4, RULE), ('LEFTPADDING', (0, 0), (-1, -1), 6),
                                                              ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    out.append(t); return [KeepTogether(out), Spacer(1, 8)]


def fig(path, caption, width=1.0):
    w, h = PILImage.open(path).size; iw = W * width
    return KeepTogether([Image(path, iw, iw * h / w), P(caption, 'cap')])


def snippet(path, start, end):
    L = open(path).read().splitlines(); return '\n'.join(L[start - 1:end])


class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                         title='WaveAudit 项目总结报告', author='Pan Zhou, Zhuoxi Han, Yujia Luo')
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id='f')
        self.addPageTemplates([PageTemplate('p', [fr], onPage=self.deco)])

    def deco(self, c, d):
        if d.page == 1: return
        c.saveState(); c.setFont('Body', 7.5); c.setFillColor(MUTED)
        c.drawString(20 * mm, 10 * mm, '交通传感器图的有向审计：从注意力修图到交通波 WaveAudit · 项目总结')
        c.drawRightString(A4[0] - 20 * mm, 10 * mm, str(d.page)); c.setStrokeColor(RULE)
        c.line(20 * mm, A4[1] - 13 * mm, A4[0] - 20 * mm, A4[1] - 13 * mm); c.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ('h1', 'h2'):
            lvl = 0 if f.style.name == 'h1' else 1; txt = f.getPlainText()
            key = f'h{id(f)}'; self.canv.bookmarkPage(key); self.canv.addOutlineEntry(txt, key, lvl, closed=lvl > 0)
            self.notify('TOCEntry', (lvl, txt, self.page, key))


S = []
# ------------------------------------------------------------------ cover
S += [Spacer(1, 45 * mm), P('交通传感器图的有向审计', 'title'), Spacer(1, 4),
      P('从“注意力修图”到基于交通波的 WaveAudit', 'subtitle'), Spacer(1, 10),
      P('项目完整总结报告：动机 · 方法 · 代码 · 训练 · 结果 · 结论', 'subtitle'), Spacer(1, 30),
      P('Pan Zhou · Zhuoxi Han · Yujia Luo', 'subtitle'),
      P(f'报告生成日期：{datetime.date.today().isoformat()}　｜　代码根目录：<font name="Courier">{ROOT}</font>', 'subtitle'),
      Spacer(1, 30)]
S.append(P('<b>一句话结论</b>：原 proposal 用 CPiRi 空间注意力加稳定性分数修图，三个基本假设都不成立，用它修图反而让预测变差。'
           '根本原因是注意力和相关性都是<b>对称</b>的，路网边却是<b>有向</b>的。我们从时间序列中读出方向：拥堵从下游往上游传，恢复从上游往下游传，'
           '据此判断方向的准确率为 71–77%（滞后相关只有 44–54%）。在此基础上提出无标签图审计方法 WaveAudit，找漏边的能力是相关性方法的 10–20 倍。'
           '下游预测方面：模型训练好之后图被改坏（冻结模型）时，修复可找回随机错边造成的 84–91% 误差；'
           '但如果直接在错图上<b>重新训练</b>，20% 的图错误几乎不影响 DCRNN。因此项目的定位是“图审计 + 部署时的图漂移修复”。', 'key'))
S.append(PageBreak())
toc = TableOfContents(); toc.levelStyles = [ParagraphStyle('t0', fontName='Bold', fontSize=10.5, leading=17, leftIndent=0),
                                            ParagraphStyle('t1', fontName='Body', fontSize=9, leading=13.5, leftIndent=14, textColor=MUTED)]
S += [P('目录', 'h1'), toc, PageBreak()]

# ------------------------------------------------------------------ 1
S += [P('1　项目背景与原始方案', 'h1'), P('1.1　问题', 'h2'),
      P('图神经网络交通预测模型（以 DCRNN 为代表）沿着一张<b>预先给定的有向传感器图</b>传播信息，'
        '边表示“上游传感器的车流会影响下游传感器”。这张图通常由路网距离构造，可能出现三类错误：'
        '<b>漏边</b>（真实连接缺失）、<b>假边</b>（不存在的连接）和<b>反向边</b>（方向画反）。模型会把这些错误当成事实。'),
      P('1.2　原 proposal 的方案', 'h2'),
      table([['步骤', '内容'],
             ['① 训练 CPiRi', 'ICLR 新模型：冻结的 Sundial-128M 时间编码器，加上无位置编码的 4 层 Transformer 空间模块（通道即 token）'],
             ['② 提取注意力', '每个时间窗口、每层的 207×207 空间注意力'],
             ['③ 稳定性分数', 'S = mean_w(rank) − λ · std_w(rank)：跨窗口排名高且稳定的边更可信'],
             ['④ 修图并评测', '在人为破坏的 METR-LA 图上删低分边、补高分边，用冻结的 DCRNN 评测下游 MAE']], [0.18, 0.82]),
      Spacer(1, 6), P('1.3　原方案隐含的三个假设', 'h2'),
      *bullets(['<b>H1</b>：注意力反映真实的路网连接。', '<b>H2</b>：跨窗口越稳定的关系越可信。', '<b>H3</b>：修好图，下游预测就会变好。']),
      P('本项目对三个假设逐一做了实测（第 6 节）。三个都不成立，因此课题转向“从时间序列中推断<b>有向</b>关系”。'),
      PageBreak()]

# ------------------------------------------------------------------ 2
S += [P('2　环境、数据与预处理', 'h1'), P('2.1　软硬件环境', 'h2'),
      table([['项目', '配置'],
             ['硬件', 'Apple M2，16 GB 统一内存，PyTorch MPS 后端（单 GPU，GPU 任务必须串行）'],
             ['Python', '3.11；独立 venv <font name="Courier">.venv</font>（--system-site-packages，复用 base 的 torch 2.12，不改动 base 环境）'],
             ['额外依赖', 'transformers 4.40.1（CPiRi/Sundial 需要）、gdown、safetensors、tables（升级以兼容 numpy 2.x）、scikit-learn、reportlab'],
             ['外部代码', '<font name="Courier">ext/CPiRi</font>（官方仓库）、<font name="Courier">ext/DCRNN</font>（官方仓库，用于数据和传感器坐标）'],
             ['权重', 'Sundial-base-128M（HF thuml/sundial-base-128m）→ <font name="Courier">data/sundial/model.safetensors</font>，软链到 CPiRi 的 ckpt 目录']],
            [0.16, 0.84]),
      *code('''# one-time environment setup
python3.11 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install transformers==4.40.1 gdown safetensors scikit-learn reportlab && pip install -U tables
git clone https://github.com/<CPiRi-repo> ext/CPiRi ; git clone https://github.com/liyaguang/DCRNN ext/DCRNN
# METR-LA: download metr-la.h5 from the Google Drive folder linked in the DCRNN README -> data/dl/DCRNN/metr-la.h5
# (use the gdown "folders" URL; the "open?id=" form fails)
huggingface-cli download thuml/sundial-base-128m model.safetensors --local-dir data/sundial
ln -s $PWD/data/sundial/model.safetensors ext/CPiRi/baselines/Sundial/ckpt/model.safetensors''', '环境搭建命令（MPS 显存水位需要设置两个环境变量，只设 HIGH 会报 invalid low watermark ratio）'),
      P('2.2　数据', 'h2'),
      table([['项目', '数值 / 说明'],
             ['METR-LA', '207 个洛杉矶高速传感器；34,272 个 5 分钟车速（2012-03-01 至 06-27）'],
             ['参考图', 'DCRNN 的 adj_mx.pkl：1,515 条非自环有向边；<b>就是路网距离高斯核、阈值 0.1</b>（误差 < 1e-7）'],
             ['缺失', '57.5 万个 0 读数（约 8%）视为缺失；100% 的 336 步窗口至少有一个传感器含 0'],
             ['划分', '按时间 70 / 10 / 20（train / val / test）；所有统计量和特征只用训练段'],
             ['距离', '直线距离（haversine，由传感器经纬度算得）可以使用；<b>路网距离是 oracle，禁用</b>（它就是参考图的定义）']],
            [0.16, 0.84]),
      Spacer(1, 6),
      P('<b>预处理</b>：pandas 3 读不了 2019 年 py2 写的 h5，因此 <font name="Courier">01_data_audit.py</font> 用 pytables 直接读 '
        '<font name="Courier">/df/block0_values</font>，存为 <font name="Courier">data/speed.npy</font>（34272×207 float32）和 '
        '<font name="Courier">data/adj_ref.npy</font>。DCRNN 输入为 [车速标准化, 一天中的时刻]；标准化用训练段的均值和方差；loss 和指标都对 0 值做 mask。'),
      P('<b>Benchmark 缺陷（我们的发现）</b>：参考图由距离核构造，所以随机加入的假边只看直线距离就能识别（AUPRC 0.95）。'
        '为此引入<b>距离匹配加边</b>：假边按真边的直线距离十分位分层采样，作为难版本。这个难版本中 45% 的假边恰好是真边的反向。', 'note'),
      PageBreak()]

# ------------------------------------------------------------------ 3 code structure
docs = {}
for f in sorted(glob.glob('scripts/*.py')):
    d = ast.get_docstring(ast.parse(open(f).read())) or ''; docs[os.path.basename(f)] = d.split('\n')[0]
role = {
    'common.py': '共享工具：加载数据、计算直线距离 E、按时间划分、<b>图破坏 corrupt()</b>、检测指标 detect_metrics()',
    'dcrnn.py': 'PyTorch 版 DCRNN：双向随机游走支撑矩阵、DiffConv、DCGRU、编码器-解码器、scheduled sampling',
    'waveaudit.py': 'WaveAudit 的可调用版本：featurize()（几何 / 数据 / 波 / 结构特征）+ audit()（5 折交叉拟合 HistGB）',
    '01_data_audit.py': '数据审计；生成 speed.npy、adj_ref.npy；核对 proposal 中的数字',
    '02_baselines.py': '非注意力 baseline：Pearson、共同缺失率、滞后相关、直线距离等',
    '03_strong_baselines.py': '更强的 baseline：去季节残差相关、滞后残差相关、偏相关',
    '04_sundial_hidden.py': '缓存冻结的 Sundial 对每个 336 步窗口的最后 token hidden（可选 mask 模式）',
    '05_train_dcrnn.py': '<b>训练 DCRNN</b>（任意图；参数为 seed、epoch、图、tag）',
    '06_cpiri_spatial.py': '<b>训练 CPiRi 空间模块</b>（在缓存 hidden 上），并抽取每层注意力',
    '07_attention_scores.py': '原方案的稳定性分数（层、方向、λ 在 val seed 上选）及解释性分析',
    '08_dcrnn_graph_eval.py': '冻结 DCRNN 的图敏感度：干净 / 破坏 / 无边 / 随机图',
    '09_weight_heuristic.py': '新边权重规则检验（局部中位数 vs 全局中位数）',
    '10_cpiri_loco.py': 'LOCO 干预式影响（已写，未运行）',
    '11_graph_gradient.py': '预测损失对邻接矩阵的梯度作为检测信号（负结果）',
    '12_control_baselines.py': '对照：Sundial 特征余弦相似度；稳定性公式套用到窗口 Pearson',
    '13_event_relations.py': '拥堵时段相关、上分位聚合、onset 事件同步',
    '14_direction.py': '单向边的方向推断：滞后相关 vs 交通波事件',
    '15_wave_direction_score.py': '交通波方向分数 W（恢复领先 − 拥堵领先）',
    '16_self_supervised_audit.py': '<b>WaveAudit 主实验</b>：特征组消融（geo / data / wave / struct）',
    '17_figures.py': '图 1–5', '21_fig_downstream.py': '图 6（下游修复）',
    '18_repair_downstream.py': '闭环：打分 → 修图（预算 k）→ 冻结 DCRNN；对比 4 种方法',
    '19_repair_budget.py': '修复预算扫描、oracle 分解、按置信度缩放权重',
    '20_repair_threshold.py': '<b>无 oracle 的阈值修复</b>（阈值在 val 上选）',
    '22_wave_bank.py': '交通波特征库：拥堵和恢复领先分开保留，多阈值、多窗口',
    '23_precision.py': '提升困难错误的精度：+bank、+bagging、+label cleaning',
}
rows = [['文件', '作用']] + [[f'<font name="Courier" size="7.6">{k}</font>', role.get(k, esc(docs.get(k, '')))] for k in
                            ['common.py', 'dcrnn.py', 'waveaudit.py'] + sorted(x for x in docs if x[0].isdigit())]
rows.append(['<font name="Courier" size="7.6">run_retrain_queue.sh</font>', '重训协议队列：4 张图上依次从头训练 DCRNN'])
rows.append(['<font name="Courier" size="7.6">report/build_report.py</font>', '生成本报告'])
S += [P('3　代码结构', 'h1'),
      *code('''Project/
|-- scripts/             # all experiment code (numbered in execution order) + shared modules
|-- ext/CPiRi, ext/DCRNN # official repositories (unmodified; CPiRi imported for Sundial + flow head)
|-- data/                # speed.npy, adj_ref.npy, road_dist.npy, hid_stride12.npy (0.9 GB), attn_stride12_s0.npy (0.96 GB),
|                        # graphs/*.npy (corrupted / repaired / identity graphs for the retrain protocol)
|-- results/             # *.csv / *.json / *.npz metrics, model checkpoints dcrnn_*.pt, cpiri_spatial_*.pt
|-- logs/                # stdout of every run
|-- figures/             # fig1-fig6 (PNG, 200 dpi)
|-- paper/main.tex       # ICLR-style paper draft
|-- EXPLORATION_LOG.md   # step-by-step log: why / engineering / result (Steps 0-37)
`-- PIVOT_PLAN.md        # direction change rationale, decision points''', '目录结构'),
      table(rows, [0.30, 0.70]), PageBreak()]

# ------------------------------------------------------------------ 4 training
S += [P('4　模型与训练', 'h1'), P('4.1　DCRNN（下游预测模型）', 'h2'),
      P('官方实现是 TensorFlow 1.x，在 M2 上无法使用，因此按官方超参数在 PyTorch 中重写（<font name="Courier">scripts/dcrnn.py</font>）。'),
      table([['超参数', '取值', '说明'],
             ['结构', '2 层编码器 + 2 层解码器 DCGRU，64 单元', '与官方一致'],
             ['扩散', 'K=2，双向随机游走支撑矩阵 [D_o⁻¹A, D_i⁻¹Aᵀ]', '每张图重新计算支撑矩阵'],
             ['输入 / 输出', '[车速, 时刻] 共 12 步 → 12 步', 'horizon 15 / 30 / 60 min 对应第 3 / 6 / 12 步'],
             ['损失', 'masked MAE（真值为 0 的位置不计）', '与官方一致'],
             ['优化', 'Adam lr=0.01, eps=1e-3；梯度裁剪 5；batch 64', '与官方一致'],
             ['学习率衰减', 'MultiStep ×0.1，在 50% / 75% / 90% epoch', '官方 100 epoch 的 [20, 30, 40, 50]，按比例压缩到 20 epoch'],
             ['Scheduled sampling', 'cl_decay = 2000', '与官方一致'],
             ['训练时长', '20 epoch，单 epoch 约 32–35 分钟（独占 GPU）', '有 CPU 任务争用时会慢到每 epoch 4.5 小时']],
            [0.2, 0.42, 0.38]), Spacer(1, 6),
      *code('''source .venv/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
# reference graph, seed 0, 20 epochs -> results/dcrnn_ref_s0.pt (+ _test.json)
nohup python scripts/05_train_dcrnn.py 0 20 > logs/05_dcrnn_ref_s0.log 2>&1 &
# any other graph:   python scripts/05_train_dcrnn.py SEED EPOCHS path/to/adj.npy TAG
python scripts/05_train_dcrnn.py 0 20 data/graphs/identity.npy rt_identity
# retrain protocol (4 graphs, serial):   scripts/run_retrain_queue.sh''', 'DCRNN 训练命令'),
      *code(snippet('scripts/05_train_dcrnn.py', 14, 18) + '\n...\n' + snippet('scripts/05_train_dcrnn.py', 38, 48), 'scripts/05_train_dcrnn.py（核心训练循环节选）'),
      table([['', 'MAE@15', 'MAE@30', 'MAE@60'], ['我们（20 epoch）', '2.75', '3.22', '3.88'], ['DCRNN 原论文（100 epoch）', '2.77', '3.15', '3.60']],
            [0.4, 0.2, 0.2, 0.2]),
      P('15 / 30 分钟基本复现；60 分钟因 epoch 少略差。', 'cap'),
      CondPageBreak(60 * mm), P('4.2　CPiRi 空间模块（原方案需要的注意力来源）', 'h2'),
      P('CPiRi 在 METR-LA 上的设置是<b>输入 336 步、输出 336 步</b>（28 小时）。完整复现需要每个 batch 把 128×207 条序列都过一遍 128M 的 Sundial，'
        '缓存版需要 21 GB，M2 16GB 上不可行。因此采用等价的两阶段方案：'),
      *bullets(['<b>阶段 1（04_sundial_hidden.py）</b>：冻结 Sundial，对 stride=12 的 2,801 个窗口缓存最后 token 的 hidden（2801×207×768，fp16，0.9 GB，约 47 分钟）。'
                '这对应官方训练第 1–10 epoch 的状态（官方从第 11 epoch 起解冻 Sundial）。',
                '<b>阶段 2（06_cpiri_spatial.py）</b>：在缓存上训练 4 层 × 12 头、d=768、无位置编码的 TransformerEncoder（pre-norm、GELU、dropout 0.3）。'
                '训练目标与 CPiRi 原版相同：经冻结的 flow-matching 头走 50 步 Euler 采样后算 masked MAE。训练时随机取 [N/2, N) 个通道的子集（CPiRi 的 rand_index）。',
                '<b>工程处理</b>：对 50 步采样反向传播会占用 18 GB（swap），改为<b>每个 Euler 步做 gradient checkpoint</b>；'
                '随机子集用 key-padding mask + loss mask 实现，保持张量形状固定，避免 MPS 反复重编译。',
                '<b>最终配置</b>：BS=4，训练窗口隔一取一（972 个），3 个 epoch，Adam 1e-3，共 3.6 小时（含注意力抽取）。']),
      *code('''python scripts/04_sundial_hidden.py 12                     # -> data/hid_stride12.npy (+ _starts.npy)
BS=4 TRSTRIDE=2 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 \\
  python scripts/06_cpiri_spatial.py stride12 3 0             # -> results/cpiri_spatial_stride12_s0.pt, data/attn_stride12_s0.npy
python scripts/07_attention_scores.py stride12_s0             # stability scores + selection on validation seeds''', 'CPiRi 训练与注意力抽取命令'),
      *code(snippet('scripts/06_cpiri_spatial.py', 32, 38), 'scripts/06_cpiri_spatial.py：按 Euler 步 checkpoint 的 flow 采样器'),
      P('<b>结果</b>：test MAE（336 步平均）CPiRi 6.53，冻结 Sundial 不加空间模块 9.36（论文为 4.62 / 8.14）。训练量不足，但空间模块明显学到了跨通道信息（误差下降 30%），'
        '所以抽出来的注意力是“对预测有用的注意力”。它不反映路网，并不是因为模型没训好。'),
      PageBreak()]

# ------------------------------------------------------------------ 5 protocol
S += [P('5　评测协议', 'h1'),
      table([['环节', '设置'],
             ['图破坏', '<b>delete/random</b>：随机删 p 比例的边；<b>add/random</b>：随机加假边；<b>add/dist_matched</b>：按真边直线距离十分位分层加假边（难版本）。'
                     'p ∈ {5, 10, 20, 50}%。新加边的权重从真实边权中随机抽取'],
             ['检测任务', '对每个有序对 (i, j) 打分（越高越像真边）。delete：在非边中找被删的边；add：在边中找假边'],
             ['检测指标', 'AUPRC（主指标）、P@K（K = 真实错误数）、P@50（阈值修复实际改动的就是前几十条）'],
             ['Seed', '<b>test 破坏 seed 1000–1004</b>；<b>validation 破坏 seed 2000–2004</b>，所有超参数（λ、层、阈值等）只在 validation 上选'],
             ['下游（冻结）', '在参考图上训练好的 DCRNN 固定不动，只换图（重新计算支撑矩阵）；test 时段 MAE@15/30/60'],
             ['下游（重训）', '在破坏图 / 修复图上从头训练 DCRNN，在同一张图上测试'],
             ['gap recovered', '(MAE_破坏 − MAE_修复) / (MAE_破坏 − MAE_干净)：0 表示等于不修，100% 表示等于干净图，负数表示比不修还差']],
            [0.17, 0.83]),
      *code(snippet('scripts/common.py', 23, 54), 'scripts/common.py：图破坏函数 corrupt()'),
      PageBreak()]

# ------------------------------------------------------------------ 6 results
S += [P('6　实验结果', 'h1'), P('6.1　原方案的三个假设都不成立', 'h2'),
      table([['假设', '实测', '结论'],
             ['H1 注意力 ≈ 路网', '注意力与邻接矩阵的 Spearman ≤ 0.07；找漏边 AUPRC 0.010（Pearson 0.045，随机 0.003）；区分真边和非边的 ROC-AUC 0.63（Pearson 0.74）',
              '注意力对预测有用，但学到的不是路网，比简单相关还弱'],
             ['H2 越稳定越可信', '窗口 Pearson：λ=0 时 0.166，λ=2 时 0.098（单调变差）；validation 永远选 λ=0；上分位 q0.9 为 0.306，反而最好',
              '交通耦合是间歇性的（只在拥堵时出现），惩罚波动等于惩罚真信号'],
             ['H3 修图 → 预测变好', '用注意力修图后冻结 DCRNN 的 gap：−46% 到 −164%（所有设置都比不修更差）', '端到端失败']],
            [0.17, 0.53, 0.30]), Spacer(1, 6),
      fig('figures/fig5_attention_vs_pearson.png', '图 5　真边与非边的分数分布：CPiRi 注意力（ROC-AUC 0.63）区分能力明显弱于 Pearson（0.74）。', 0.82),
      fig('figures/fig3_stability_vs_quantile.png', '图 3　窗口聚合方式与检测 AUPRC：稳定性惩罚（λ>0）一直更差，上分位 q0.9 最好。', 0.82),
      P('6.2　根本原因：对称关系无法表示有向图', 'h2'),
      P('注意力、Pearson、Sundial 特征余弦相似度都是对称量（s_ij = s_ji）。在距离匹配的假边中 <b>45% 恰好是真边的反向</b>。'
        '对称分数在这类边上，原理上只能达到随机水平（论文草稿中的命题 1）。传统的滞后相关在 1,111 条单向边上判断方向的准确率只有 44–54%。'),
      P('6.3　交通波（LWR 运动波理论）给出方向', 'h2'),
      P('拥堵从下游往上游传（下游先堵），恢复从上游往下游传（上游先通）。用持续的事件来定义：'
        'onset = 连续 30 分钟高于阈值后跌破；recovery = 低于阈值之后回到高位。再统计 i 的事件之后 K 步内 j 是否出现同类事件。'),
      table([['方向信号（1,111 条单向边）', '方向准确率', '覆盖率'],
             ['滞后相关 / 滞后残差相关', '44–54%', '—'], ['组合分数 W = 恢复领先 − 拥堵领先（第一版）', '62.1%', '高'],
             ['拥堵领先 on_40_3（40 mph，15 分钟窗口）', '<b>70.9%</b>', '84%'], ['拥堵领先 on_40_6（30 分钟窗口）', '70.1%', '89%'],
             ['恢复领先 rc_50_3（50 mph，15 分钟窗口）', '<b>77.4%</b>', '38%'], ['恢复领先 rc_50_6', '75.4%', '47%']],
            [0.6, 0.2, 0.2], hl=[3, 5]), Spacer(1, 6),
      fig('figures/fig1_wave_event.png', '图 1　真实拥堵事件：单向边 155→160（路网距离 1.7 km），5 月 2 日早高峰。下游先堵（领先 10 分钟），上游先恢复（领先 15 分钟）。', 0.9),
      fig('figures/fig2_direction_accuracy.png', '图 2　方向判断准确率：滞后相关接近随机，事件顺序明显更好。', 0.82),
      P('6.4　WaveAudit：不需要标签的自监督图审计', 'h2'),
      P('核心想法：破坏后的图<b>大部分仍然是对的</b>，可以把它的边当作带噪声的标签，学习 P(边 | 两个传感器的特征)。'
        '对有序对做 5 折交叉拟合，保证每对都由“没见过它自己标签”的模型打分。整个过程不需要参考图，也不需要错误标签。'),
      table([['特征组', '内容'],
             ['geo', '直线距离、j 在 i 周围的 kNN 排名'],
             ['data', 'Pearson（mask 缺失）、窗口 Pearson 上分位 q0.9、去季节残差相关、两个方向的滞后相关、共同缺失率'],
             ['wave', '交通波方向分数 W_ij、W_ji（Step 35 后扩展为特征库：拥堵 / 恢复领先分开，两个方向，多阈值、多窗口）'],
             ['struct', '在破坏图上算：反向边是否存在、三种两跳路径数、i 的出度、j 的入度']], [0.14, 0.86]),
      *code(open('scripts/waveaudit.py').read().split('\n', 2)[2], 'scripts/waveaudit.py（完整代码）'),
      table([['方法（AUPRC，p = 5 / 10 / 20%）', '漏边', '距离匹配假边', '随机假边'],
             ['随机', '.002/.003/.007', '.047/.095/.158', '—'],
             ['CPiRi 注意力 + 稳定性分数（原方案）', '.010/.009/.015', '.054/.108/.190', '—'],
             ['Pearson', '.022/.045/.055', '.073/.138/.233', '—'],
             ['只用直线距离', '—', '—', '.952/.956/.960'],
             ['data（时间序列特征）', '.055/.079/.138', '.088/.159/.278', '—'],
             ['data + wave', '.087/.144/.190', '.092/.163/.284', '—'],
             ['只用 struct', '.284/.269/.306', '.257/.313/.401', '.875/.861/.870'],
             ['完整版但去掉“反向边”特征', '.321/.369/.443', '.313/.371/.472', '—'],
             ['<b>完整 WaveAudit</b>', '<b>.424/.435/.505</b>', '<b>.375/.416/.507</b>', '<b>.968/.980/.982</b>']],
            [0.4, 0.2, 0.2, 0.2], hl=[9]),
      P('WaveAudit 为 3 个 test seed 的均值，其余为 5 个。只加入交通波方向，漏边检测就提升 1.4–1.8 倍（纯时间序列的贡献）。去掉“反向边”特征后仍保持 0.32–0.44，说明结果不是靠单一特征作弊。', 'cap'),
      fig('figures/fig4_detection_results.png', '图 4　p=10% 时各方法的检测 AUPRC。', 0.85)]

# precision table (live)
prec = {}
if os.path.exists('logs/23_precision_light.log'):
    for line in open('logs/23_precision_light.log'):
        m = re.match(r"(\w+) (\w+) ([\d.]+) (\d+) (\{.*\})", line.strip())
        if m: prec[(m[1], m[2], m[3], m[4])] = ast.literal_eval(m[5])
if prec:
    rows = [['设置', 'seed', 'base', '+bank', '+bank+bag']]
    for k, v in prec.items(): rows.append([f'{k[0]}/{k[1]} p={float(k[2]):.0%}', k[3], f"{v['base']:.3f}", f"{v['+bank']:.3f}", f"{v['+bank+bag']:.3f}"])
    import numpy as np
    mb = np.mean([v['base'] for v in prec.values()]); mk = np.mean([v['+bank'] for v in prec.values()]); mg = np.mean([v['+bank+bag'] for v in prec.values()])
    rows.append(['<b>均值</b>', f'{len(prec)} 组', f'<b>{mb:.3f}</b>', f'<b>{mk:.3f}</b>', f'<b>{mg:.3f}</b>'])
    S += [CondPageBreak(70 * mm), P('6.5　提升困难错误的精度（进行中）', 'h2'),
          P(f'<font name="Courier">23_precision.py</font>（轻量版，已完成 {len(prec)} / 12 组）：+bank 加入交通波特征库，+bag 对 5 种交叉拟合划分取平均。指标为 AUPRC。'),
          table(rows, [0.36, 0.1, 0.18, 0.18, 0.18], hl=[len(rows) - 1]),
          P('目前每一组 +bank 都优于 base，bagging 多数情况下再提升一点。label cleaning 变体在两组上不稳定，且内存开销大，轻量版中已去掉。', 'cap')]

S += [PageBreak(), P('6.6　下游预测：场景 A（冻结模型：训练用正确图，部署时图出错）', 'h2'),
      table([['图（MAE@60，mph）', '5%', '10%', '20%', '50%'],
             ['正确参考图', '3.878', '', '', ''],
             ['漏边', '3.937', '4.043', '4.205', '4.970'],
             ['距离匹配假边', '4.043', '4.153', '4.337', '4.664'],
             ['随机假边', '4.106', '4.318', '4.530', '5.022'],
             ['无边（单位阵）', '5.340', '', '', ''], ['同密度随机图', '5.688', '', '', '']],
            [0.36, 0.16, 0.16, 0.16, 0.16]),
      P('p=20% 时 MAE@60 上升 0.33–0.65，是破坏 seed 标准差的 5–11 倍（决策点 1 通过）。错图比无图还差。', 'cap'),
      table([['修复方法（gap recovered @60）', '漏边 10% / 20%', '距离匹配假边 10% / 20%', '随机假边 10% / 20%'],
             ['随机', '−148% / −112%', '−42% / −27%', '−29% / −13%'],
             ['CPiRi 注意力（原方案）', '−164% / −97%', '−55% / −91%', '−48% / −46%'],
             ['Pearson', '−82% / −48%', '−70% / −35%', '−8% / +11%'],
             ['WaveAudit，预算 k（oracle 错误数）', '+4% / +11%', '+10% / +12%', '+93% / +91%'],
             ['WaveAudit，预算 k/2', '+16% / +14%', '+18% / +22%', '—'],
             ['Oracle 修复（正确的边，权重取中位数）', '+81% / +83%', '—', '—'],
             ['<b>WaveAudit 阈值修复（无 oracle），p = 5 / 10 / 20%</b>', '<b>+29 / +15 / +7%</b>', '<b>+24 / +15 / +9%</b>', '<b>+84 / +90 / +91%</b>']],
            [0.37, 0.21, 0.21, 0.21], hl=[7]),
      P('阈值在 validation（seed 2000–2002，val 时段）上按破坏模式选，跨 p 共用：delete 选 t=0.8，add 选 t=0.05。新加边的权重 = 全局中位数 × 分数。', 'cap'),
      fig('figures/fig6_downstream_repair.png', '图 6　20% 破坏下，只有 WaveAudit 的修复对冻结 DCRNN 有正收益。', 0.95),
      P('<b>为什么困难错误找回得少</b>：一次错误修改的伤害约等于一次正确修改的收益。按真实错误数全部修改时精度只有约 45%，两者几乎抵消。'
        'Oracle 修复能找回约 81%，说明权重误差只占约 18%，<b>瓶颈是检测精度</b>。阈值规则会自动变保守：只改几十条最有把握的边，精度 0.56–0.77。', 'note'),
      P('6.7　下游预测：场景 B（重训：图一开始就有错，模型在这张图上训练）', 'h2'),
      table([['训练和测试用的图（DCRNN seed 0，20 epoch）', 'MAE@15', 'MAE@30', 'MAE@60'],
             ['正确参考图', '2.747', '3.218', '3.878'],
             ['delete 20%（seed 1000）破坏图', '2.761', '3.234', '3.871'],
             ['delete 20% 阈值修复图（改动 51 条，对 38 条）', '2.753', '3.221', '3.872'],
             ['add/dist 20% 破坏图', '2.757', '3.225', '3.887'],
             ['add/dist 20% 阈值修复图（改动 39 条，对 32 条）', '2.758', '3.229', '3.875'],
             ['对照：冻结模型换上 delete / add-dist 20% 破坏图', '2.88 / 2.90', '3.43 / 3.48', '4.21 / 4.34'],
             ['无边图重训', '运行中', '', '']],
            [0.52, 0.16, 0.16, 0.16]),
      P('<b>关键发现</b>：在破坏图上重新训练后，MAE 与参考图的差距 ≤ 0.015，量级与 seed 噪声相同。场景 A 的损失<b>完全来自“训练用的图 ≠ 测试用的图”</b>，而不是错图本身。'
        'DCRNN 能在训练中适应 20% 的边错误，所以修复训练用的图对预测没有可测量的收益。', 'note'),
      PageBreak()]

# ------------------------------------------------------------------ 7 negatives
S += [P('7　负结果与工程教训', 'h1'),
      table([['尝试', '结果', '解读'],
             ['预测损失梯度 −∂L/∂A_ij 作为检测信号', '漏边 AUPRC 0.006（随机 0.004）；单次 16 分钟', '冻结模型对单条缺边的局部响应很弱，放弃'],
             ['原 proposal 的新边权重规则（相邻边中位数）', '权重 MAE 0.226，全局中位数是 0.212', '规则无益；改用全局中位数 × 分数'],
             ['按真实错误数全部修改', '精度约 45%，只找回 4–12%', '应保守修改，用阈值控制'],
             ['label cleaning（confident learning）', '两组结果一升一降，且内存开销大', '暂时放弃'],
             ['Sundial 的缺失 mask', '发现 CPiRi 把 0 mph 当真实读数传入；Sundial 自带 mask 通道', '已实现（mask 选项），未完整评测']],
            [0.3, 0.38, 0.32]), Spacer(1, 8),
      P('<b>工程教训</b>', 'h2'),
      *bullets(['MPS 只有一个 GPU：两个 GPU 任务并行时，每个都慢 5 倍以上（Sundial + DCRNN 并行时一个 epoch 要 56 分钟），必须串行。',
                'CPU 上的 HistGB 与 GPU 训练争用统一内存，会触发 swap：DCRNN 一个 epoch 从 34 分钟变成 4.5 小时；一次精度实验因此被系统按内存不足中止。'
                '现在给 CPU 任务限制线程数（OMP_NUM_THREADS=4）。',
                '对 flow-matching 采样器反向传播：必须每个 Euler 步做 checkpoint；MPS 的 HIGH 和 LOW 水位要同时设置。',
                'macOS 没有 <font name="Courier">timeout</font> 命令；pandas 3 读不了旧 h5；gdown 要用 folders URL。']),
      PageBreak()]

# ------------------------------------------------------------------ 8 conclusions
S += [P('8　结论', 'h1'), P('8.1　可以成立的主张', 'h2'),
      *bullets(['<b>负结果，有理论支撑</b>：对称关系（注意力、相关性、特征相似度）无法修复有向图；CPiRi 注意力修图会让预测变差。',
                '<b>时间序列方法创新</b>：用交通波的事件顺序推断方向，准确率 71–77%（滞后相关 44–54%）；拥堵和恢复信号分开使用比合成更好。',
                '<b>WaveAudit</b>：无标签、交叉拟合的自监督图审计；漏边检测是相关性方法的 10–20 倍，难版本假边是 2–5 倍。',
                '<b>部署时的图漂移修复</b>：模型训练好之后图被改坏（传感器搬迁、ID 错配、路网更新）时，无 oracle 修复可找回随机错误 84–91% 的损失，困难错误 7–29%。',
                '<b>Benchmark 修正</b>：METR-LA 的图是距离核，随机加边太容易，必须使用距离匹配的难版本，并禁用路网距离。']),
      P('8.2　不能成立的主张', 'h2'),
      *bullets(['“修好训练用的图能让预测更准”：在重训场景下，20% 的图错误对 DCRNN 没有可测量的影响。']),
      P('8.3　局限', 'h2'),
      *bullets(['只有 1 个 DCRNN 训练 seed、1 个数据集（METR-LA）；结构特征可能依赖“图由距离核构造”这一事实。',
                'CPiRi 因算力限制训练不足（3 个 epoch，一半数据）。',
                '方向反了、传感器 ID 互换这两类错误还没有测；交通波特征依赖拥堵事件，拥堵很少的路段没有覆盖。']),
      P('9　进行中与后续计划', 'h1'),
      table([['任务', '状态', '目的'],
             ['无边图重训 DCRNN', '运行中（约 11 小时）', '衡量 DCRNN 重训时对预定义图的依赖程度'],
             ['精度提升（+bank、+bag）', f'运行中（{len(prec)}/12 组）', '提高困难错误的修复率'],
             ['用新特征重跑阈值修复（场景 A）', '待做', '检验 7–29% 能否提高'],
             ['第二个训练 seed', '待做（约 11 小时）', '统计显著性'],
             ['PEMS-BAY / PEMS04/08', '待做', '泛化，以及图不是由距离核构造的情况'],
             ['方向反了、ID 互换两类错误', '待做', '完善 benchmark'],
             ['论文与 slides 改为“审计 + 漂移修复”的定位', '待做', '对外材料与结论一致']],
            [0.4, 0.25, 0.35]),
      PageBreak()]

# ------------------------------------------------------------------ appendix
S += [P('附录 A　完整复现命令（按顺序）', 'h1'),
      *code('''source .venv/bin/activate
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5   # every GPU job; run GPU jobs serially
# --- data + baselines (CPU, minutes)
python scripts/01_data_audit.py                 # speed.npy, adj_ref.npy, results/01_data_audit.json
python scripts/02_baselines.py                  # results/baseline_scores.npz, 02_baselines_detection.csv
python scripts/03_strong_baselines.py           # residual / partial correlation
# --- CPiRi (GPU, ~0.8 h + ~3.6 h)
python scripts/04_sundial_hidden.py 12
BS=4 TRSTRIDE=2 python scripts/06_cpiri_spatial.py stride12 3 0
python scripts/07_attention_scores.py stride12_s0
python scripts/12_control_baselines.py          # Sundial cosine, stability on windowed Pearson
# --- time-series relations + direction (CPU)
python scripts/13_event_relations.py            # results/event_scores.npz
python scripts/14_direction.py
python scripts/15_wave_direction_score.py       # results/wave_direction_W.npy
python scripts/22_wave_bank.py                  # results/wave_bank.npz
# --- WaveAudit detection (CPU, ~30-60 min)
python scripts/16_self_supervised_audit.py
ABL=struct python scripts/16_self_supervised_audit.py
LIGHT=1 OMP_NUM_THREADS=4 python scripts/23_precision.py
# --- DCRNN + downstream (GPU)
python scripts/05_train_dcrnn.py 0 20           # ~11 h  -> results/dcrnn_ref_s0.pt
python scripts/08_dcrnn_graph_eval.py ref_s0    # sensitivity (frozen)
python scripts/18_repair_downstream.py ref_s0   # repair with budget k, 4 methods
python scripts/19_repair_budget.py ref_s0       # budget sweep + oracle
python scripts/20_repair_threshold.py ref_s0 && EXT=1 python scripts/20_repair_threshold.py ref_s0
scripts/run_retrain_queue.sh                    # retrain protocol, 4 x ~11 h
python scripts/05_train_dcrnn.py 0 20 data/graphs/identity.npy rt_identity
# --- figures + report
python scripts/17_figures.py && python scripts/21_fig_downstream.py
python report/build_report.py''', '所有实验的复现顺序'),
      P('附录 B　核心代码节选', 'h1'),
      *code(snippet('scripts/dcrnn.py', 7, 16) + '\n...\n' + snippet('scripts/dcrnn.py', 19, 31), 'scripts/dcrnn.py：支撑矩阵与扩散卷积'),
      *code(snippet('scripts/22_wave_bank.py', 8, 22), 'scripts/22_wave_bank.py：交通波事件与领先共现率'),
      *code(snippet('scripts/20_repair_threshold.py', 32, 38), 'scripts/20_repair_threshold.py：阈值修复规则'),
      P('附录 C　结果文件索引', 'h1'),
      table([['文件', '内容'],
             ['results/02_*, 03_*, 12_*, 13_*, 15_*.csv', 'baseline、对照组、事件关系、交通波分数的检测指标'],
             ['results/07_attn_detection_stride12_s0.csv、07_attn_info_*.json', '原方案注意力的检测结果、选出的配置、与其他分数的 Spearman 相关'],
             ['results/16_ssl_audit.csv、16_ssl_auditstruct.csv', 'WaveAudit 特征组消融'],
             ['results/08_dcrnn_graph_sensitivity_ref_s0.csv', '冻结 DCRNN 的图敏感度'],
             ['results/18_*, 19_*, 20_*.csv', '修复闭环、预算扫描、阈值修复'],
             ['results/dcrnn_*_test.json', '每次 DCRNN 训练的 test MAE / RMSE'],
             ['results/cpiri_stride12_s0.json', 'CPiRi 训练曲线和 test MAE'],
             ['EXPLORATION_LOG.md', '每一步的原因 / 工程 / 结果（Steps 0–37）']], [0.5, 0.5])]

out = 'report/WaveAudit_Project_Report.pdf'
Doc(out).multiBuild(S); print('wrote', out)
