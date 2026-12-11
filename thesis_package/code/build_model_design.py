"""Bilingual (zh paragraph + EN paragraph) model-design document:
thesis_package/explainer/model_design.md -> thesis_package/explainer/model_design.pdf
Lines starting with 'EN: ' are set as the English paragraph under the preceding Chinese one.
Placeholders [[TABLE:*]] / [[FIG:*]] are filled from results/107, 110, 111, 112, 113, 115 json and dual/*.json (no hand-typed numbers).
Usage: PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_model_design.py"""
import os, json, glob, datetime, re
PKC = os.path.dirname(os.path.abspath(__file__))
src = open(f'{PKC}/build_pdf.py', encoding='utf-8').read()
exec(src[:src.index('# ------------------------------------------------------------------ logic framework diagram')])  # fonts, styles, md(), table()
from reportlab.lib.utils import ImageReader
P = '/home/pzhou27/project/ML_task'; R = f'{P}/results'; EXP = f'{PK}/explainer'; OUT = f'{EXP}/model_design.pdf'
S['en'] = ParagraphStyle('en', parent=S['body'], textColor=colors.HexColor('#3b5b7a'), fontSize=8.8, leading=13.2, spaceAfter=7)
J = lambda f: json.load(open(f'{R}/{f}'))
SUM = J('111_dual_summary.json'); T = SUM['table']
f2 = lambda v: f'{v:.1f}'
NOTE = lambda zh, en: [Paragraph(inline(zh), S['cap']), Paragraph(inline(en), S['en'])]

SC = [('S0|all', '输入完整 S0 / complete'), ('S1_0.3|all', '随机抹掉 30% / random 30%'), ('S2|clean12', 'S2 完整 / clean12'),
      ('S2|gap12', 'S2 有缺口 / gap12'), ('S2|down<1h', '坏 <1h / down <1h'), ('S2|down1-24h', '坏 1–24h / down 1–24h'), ('S2|down>=1d', '坏 ≥1天 / down ≥1d')]


def cell(k, c):
    v = T.get(k, {}).get(c)
    if not isinstance(v, dict) or v.get('mean') is None: return '–'
    return f"{v['mean']:.1f}" + (f" ± {v['sd']:.1f}" if v.get('sd') is not None else '')


def t111(rows):
    out = [['模型 / Model'] + [n for _, n in SC]]
    for k, nm in rows:
        if k in T: out.append([nm] + [cell(k, c) for c, _ in SC])
    return table(out)


MAIN = [('profile', '日历均值（不用实时输入） / calendar profile (no live input)'), ('tf_self', '只用自身（路径 A） / own data only (path A)'),
        ('graph_true', '只用邻居（路径 B） / neighbours only (path B)'), ('tf_flat_true', '扁平融合 / flat fusion'),
        ('tf_gate_shuffle', '门控 + 打乱的图 / gate + shuffled graph'), ('tf_gate_euclid', '门控 + 直线距离 kNN / gate + straight-line kNN'),
        ('tf_gate_true', '**门控 + 真实路网（主模型） / gate + real road graph (main)**')]
BACK = [('mlp_self', 'MLP 只用自身 / MLP own only'), ('mlp_gate_true', 'MLP + 门控 / MLP + gate'),
        ('stid_clean', 'STID 只用干净数据训练 / STID clean-trained'), ('stid_self', 'STID 故障课程训练 / STID outage-trained'),
        ('stid_gate_true', 'STID + 门控 / STID + gate'), ('tf_self', 'Sundial-Transformer 只用自身 / own only'),
        ('tf_gate_true', '**Sundial-Transformer + 门控（主模型） / + gate (main)**')]


def tab_missing():
    d = J('107_missing_stats.json'); out = [['Scope', 'Detectors', 'Missing', 'Detectors with ≥1-day outage',
                                           'Detector-days with ≥1 h missing', 'Outages per detector-month',
                                           'Outage length (h) p50 / p90 / p99']]
    for k, nm in [('all', 'All'), ('inservice', 'In service'), ('slice', 'This slice')]:
        x = d[k]; r = x['run_len_h_pct_50_90_99']
        out.append([nm, str(x['n_sensors']), f"{100 * x['missing_frac']:.1f}%", f"{100 * x['sensors_with_any_outage_ge_1d']:.1f}%",
                    f"{100 * x['sensor_days_with_ge_1h_missing']:.1f}%", f"{x['outages_per_sensor_month']:.1f}", ' / '.join(f'{v:g}' for v in r)])
    return table(out, frac=[11, 11, 9, 16, 17, 15, 21]) + [Paragraph(inline('Source: results/107_missing_stats.json, GO-MO January–June 2024.'), S['en'])]


def tab_hparams():
    cfg = json.load(open(f'{R}/dual/h1_c500_dense__tf_gate_true_nid__s0.json'))['cfg']; npar = '–'
    for f in glob.glob(f'{P}/logs/108_*gate_true*s0*.log'):
        m = re.search(r'params ([\d.]+)M', open(f).read())
        if m and 'tf' in f: npar = m.group(1) + 'M'; break
    rows = [['项目 / Item', '取值 / Value', '说明 / Note'],
            ['隐藏维度 / hidden dim D', str(cfg['D']), 'token 与两路共用 / shared by token and both paths'],
            ['Transformer 层数 / layers', f"{cfg['LAYERS']}（8 头 / heads）", '路径 A，dropout 0.1 / path A, dropout 0.1'],
            ['历史长度 / context', '336 步（3.5 天）+ 最近 12 步', 'Sundial 冻结编码 / frozen Sundial encoding (768-d)'],
            ['预测长度 / horizon', '12 步（3 小时）', '每小时一个预测起点 / one origin per hour'],
            ['邻居 / neighbours', '上下游 × 1/2 跳 / up-/downstream × 1/2 hops', 'OSM 有向图，1,595 条边 / directed OSM graph, 1,595 edges'],
            ['门 / gate', 'MLP(9 → 32 → 12) + sigmoid', '输入：5 个可用性特征 + 4 个覆盖率 / 5 availability + 4 coverages'],
            ['辅助损失权重 / AUX', str(cfg['AUX']), 'MAE(y) + AUX·[MAE(y_A) + MAE(y_B)]'],
            ['干净 batch 概率 / PCLEAN', str(cfg['PCLEAN']), f"其余用 {cfg['K']} 份训练供体缓存 / else one of {cfg['K']} training-donor caches"],
            ['额外整段抹掉 / extra whole-history drop', f"p = {cfg['RANDP']}，比例 U[0, {cfg['RANDMAX']}]", '模拟大面积断线 / simulates wide outages'],
            ['优化 / optimiser', 'AdamW 1e-3, wd 1e-4, cosine', f"{cfg['EPOCHS']} epochs, batch 8, clip 3, bf16"],
            ['参数量 / parameters', npar, '不含冻结的 Sundial / excluding frozen Sundial'],
            ['选模型 / model selection', '验证集最佳 epoch / best validation epoch', '验证也套真实训练供体掩码 / validation uses a real training-donor mask']]
    return table(rows)


def tab_gate():
    out = [['模型 / Model', 'clean12', 'gap12', '坏 <1h / down <1h', '坏 1–24h / down 1–24h', '坏 ≥1天 / down ≥1d']]
    for k, nm in [('tf_gate_true', '门控 + 真实路网（主） / main'), ('tf_gate_euclid', '门控 + 直线距离 / straight-line'), ('tf_gate_shuffle', '门控 + 打乱 / shuffled'),
                  ('mlp_gate_true', 'MLP + 门控 / MLP + gate'), ('stid_gate_true', 'STID + 门控 / STID + gate')]:
        g = T.get(k, {}).get('gate')
        if g: out.append([nm] + [f"{g[s]:.2f}" for s in ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']])
    return table(out) + NOTE('门值 g 是给路径 B（邻居）的权重，3 个种子平均。', 'Gate value g is the weight given to path B (neighbours), averaged over 3 seeds.')


def tab_density():
    d = J('112_density_strata.json'); o = d['overall']; D = d['density']
    out = [['额外抹掉比例 q / extra drop q'] + [f'{m}：坏 / down' for m in D] + ['日历均值 / profile']]
    for q in D['gate']:
        out.append([q] + [f"{D[m][q]['down']:.1f}" for m in D] + [f"{D['gate'][q]['profile_down']:.1f}"])
    txt = (f"逐检测器（n = {d['n_sensors_with_down']}）：门控相对只用自身平均好 {100 * o['gain_vs_self_mean']:.1f}%"
           f"（95% CI {100 * o['ci'][0]:.1f}–{100 * o['ci'][1]:.1f}%），{100 * o['frac_sensors_better']:.0f}% 的检测器变好；相对直线距离图 {100 * o['gain_vs_euclid_mean']:+.1f}%"
           f"（CI {100 * o['ci_euclid'][0]:+.1f}–{100 * o['ci_euclid'][1]:+.1f}%）。与最近邻距离的 Spearman ρ = {d['nn_dist_m']['spearman_gain']:.2f}，"
           f"与 1 跳度数 ρ = {d['deg1']['spearman_gain']:.2f}，与 2 跳度数 ρ = {d['deg2']['spearman_gain']:.2f}（p = {d['deg2']['p']:.3f}）。")
    ten = (f"Per detector (n = {d['n_sensors_with_down']}): the gate is {100 * o['gain_vs_self_mean']:.1f}% better than own-only on average "
           f"(95% CI {100 * o['ci'][0]:.1f}–{100 * o['ci'][1]:.1f}%), {100 * o['frac_sensors_better']:.0f}% of detectors improve; vs the straight-line graph {100 * o['gain_vs_euclid_mean']:+.1f}% "
           f"(CI {100 * o['ci_euclid'][0]:+.1f}–{100 * o['ci_euclid'][1]:+.1f}%). Spearman ρ with nearest-neighbour distance = {d['nn_dist_m']['spearman_gain']:.2f}, "
           f"with 1-hop degree = {d['deg1']['spearman_gain']:.2f}, with 2-hop degree = {d['deg2']['spearman_gain']:.2f} (p = {d['deg2']['p']:.3f}).")
    return table(out) + NOTE('表中为真实坏掉的检测器上的 MAE（gate = 主模型，self = 只用自身，euclid = 直线距离图，flat = 扁平融合）。' + txt,
                             'Table: MAE on really-down detectors (gate = main model, self = own only, euclid = straight-line graph, flat = flat fusion). ' + ten)


def tab_pems():
    d = J('113_pems_summary.json'); cols = ['S0|all', 'S2|clean12', 'S2|down<1h', 'S2|down1-24h', 'S2|down>=1d']
    out = [['数据 / Data', '模型 / Model', '完整 / S0', 'clean12', '坏 <1h', '坏 1–24h', '坏 ≥1天']]
    NM = {'stid_clean': 'STID 干净训练 / clean-trained', 'stid_self': 'STID 故障训练 / outage-trained', 'stid_gate': 'STID + 门控 / + gate',
          'stid_gate_shuffle': 'STID + 门控 + 打乱图 / + gate, shuffled', 'profile': '日历均值 / profile'}
    for ds, v in d.items():
        for k, nm in NM.items():
            if k in v['table']: out.append([ds, nm] + [f"{v['table'][k].get(c, float('nan')):.1f}" for c in cols])
    return table(out) + NOTE('PEMS 用 STID 作路径 A（无 Sundial 缓存）；h1_c500_dense 行为 GO-MO 的同一协议。3 个种子平均。',
                             'PEMS uses STID as path A (no Sundial cache); the h1_c500_dense rows are GO-MO under the same protocol. Mean of 3 seeds.')


def tab_new():
    d = SUM.get('new_sensors', {}); out = [['模型 / Model', '新检测器 MAE / new detectors', '已有检测器 / seen', '理想参照：自身日历均值 / oracle own profile']]
    for k, nm in [('tf_gate_true', '门控 + 真实路网 / gate + road'), ('tf_gate_euclid', '门控 + 直线距离 / gate + straight-line'), ('tf_self', '只用自身 / own only')]:
        if k in d: x = d[k]['S2']; out.append([nm, f2(x['new']), f2(x['seen']), f2(x['new_profile_oracle'])])
    return table(out) + NOTE('S2 场景，3 种划分平均。', 'S2 scenario, mean over 3 splits.')


def tab_data():
    d = J('110_data_ablation_gomo.json'); base = d['AR_own']['MAE_all']
    NM = {'HA_cal': '日历均值 / calendar mean', 'AR_own': '自身 12 步（基线） / own 12 steps (baseline)', 'AR_own+day': '+ 昨天同一时刻 / + same time yesterday',
          'AR_own+week': '+ 上周同一时刻 / + same time last week', 'AR_own+occ': '+ 占有率 / + occupancy', 'AR_own+speed': '+ 速度 / + speed',
          'AR_own+graph': '+ 图邻居 / + graph neighbours', 'AR_own+wx_now': '+ 实况天气 / + current weather', 'AR_own+wx_fcst': '+ 天气预报 / + weather forecast',
          'AR_cheap': '自身 + 占有率 + 昨天 + 上周 / own + occ + day + week', 'AR_all': '全部 / all'}
    out = [['特征 / Features', 'MAE', '相对基线 / vs baseline', '异常时段 MAE / abnormal windows']]
    for k, nm in NM.items():
        if k in d: x = d[k]; out.append([nm, f"{x['MAE_all']:.2f}", f"{x['MAE_all'] - base:+.2f}", f"{x['MAE_abnormal']:.1f}"])
    return table(out) + NOTE('日历残差上的 ridge 回归，results/110_data_ablation_gomo.json。', 'Ridge regression on the calendar residual, results/110_data_ablation_gomo.json.')


def tab_baselines():
    f = f'{R}/115_baselines_summary.json'
    if not os.path.exists(f):
        return NOTE('状态：实验进行中（DCRNN 6 个任务运行中，GinAR 与 CPiRi 冒烟测试中；任务号见 logs/115_jobids.txt）。结果出来后运行 scripts/115_baselines_summary.py，再重新生成本 PDF，此处会自动填表。',
                    'Status: in progress (6 DCRNN jobs running; GinAR and CPiRi in smoke tests; job ids in logs/115_jobids.txt). Once finished, run scripts/115_baselines_summary.py and rebuild this PDF; the table will be filled here automatically.')
    d = json.load(open(f)); tb = d['table']; cols = ['S0|all', 'S2|clean12', 'S2|down<1h', 'S2|down1-24h', 'S2|down>=1d']
    out = [['模型 / Model', '完整 / S0', 'clean12', '坏 <1h', '坏 1–24h', '坏 ≥1天', '种子 / seeds']]
    for k, v in tb.items():
        out.append([k] + [f"{v[c]['mean']:.1f}" + (f" ± {v[c]['sd']:.1f}" if 'sd' in v[c] else '') for c in cols] + ['' if k == 'profile' else str(len(v['S0|all']['seeds']))])
    return table(out) + NOTE('<m>_self = 故障课程训练（公平对比）；<m>_clean = 只用干净数据训练（现成版本）。', '<m>_self = trained with the outage curriculum (fair); <m>_clean = trained on clean data only (off-the-shelf).')


def fig(p, cap_zh, cap_en, width=W * .95):
    if not os.path.exists(p): return []
    iw, ih = ImageReader(p).getSize(); h = width * ih / iw
    if h > 110 * mm: width, h = width * 110 * mm / h, 110 * mm
    return [CondPageBreak(h + 22 * mm), Image(p, width=width, height=h), Paragraph(inline(cap_zh), S['cap']), Paragraph(inline(cap_en), S['en'])]


REPL = {'[[TABLE:missing]]': tab_missing, '[[TABLE:hparams]]': tab_hparams, '[[TABLE:main]]': lambda: t111(MAIN), '[[TABLE:gate]]': tab_gate,
        '[[TABLE:backbone]]': lambda: t111(BACK), '[[TABLE:density]]': tab_density, '[[TABLE:pems]]': tab_pems, '[[TABLE:new]]': tab_new,
        '[[TABLE:data]]': tab_data, '[[TABLE:baselines]]': tab_baselines,
        '[[FIG:model]]': lambda: fig(f'{EXP}/fig_model.png', '图 1　双路门控模型结构（中文）。', 'Figure 1. Dual-path gated model (Chinese labels).')
        + fig(f'{EXP}/fig_model_en.png', '图 1b　同一结构（英文标注）。', 'Figure 1b. The same model (English labels).'),
        '[[FIG:fig14]]': lambda: fig(f'{FIG}/fig14_gate_by_outage.png', '图 2　门值随断线时长变化。', 'Figure 2. Gate value by outage length.')}
story, buf, tmp = [], [], f'{EXP}/_md_part.md'


def flush():
    if buf: open(tmp, 'w', encoding='utf-8').write('\n'.join(buf)); story.extend(md(tmp)); buf.clear()


for L in open(f'{EXP}/model_design.md', encoding='utf-8').read().split('\n'):
    if L.strip() in REPL: flush(); story.extend(REPL[L.strip()]())
    elif L.lstrip().startswith('EN: ') and not L.lstrip().startswith('- '): flush(); story.append(Paragraph(inline(L.strip()[4:]), S['en']))
    else: buf.append(L)
flush(); os.remove(tmp)
title = [Spacer(1, 45 * mm), Paragraph(latwrap('缺失输入下的交通预测：双路门控模型的构建过程'), S['title']),
         Paragraph(latwrap('Traffic Forecasting with Missing Inputs: How the Dual-Path Gated Model Was Built'), S['sub']), Spacer(1, 10 * mm),
         Paragraph(latwrap('从任务定义、测试协议、部件设计、结构对比，到最终模型的选择（中英对照）'), S['sub']),
         Paragraph(latwrap('From task and protocol, through component design and comparisons, to the final choice (Chinese / English)'), S['sub']), Spacer(1, 20 * mm),
         Paragraph(latwrap(f'GO-MO 马德里 2024 · {datetime.date.today():%Y-%m-%d} · 表格由 results/ 自动生成 / tables generated from results/'), S['sub']), PageBreak()]


def on_pg(c, doc):
    c.saveState(); c.setFont('LAT', 7.5); c.setFillColor(INK2)
    if doc.page > 1:
        c.drawString(18 * mm, 10 * mm, 'Dual-path gated model: design record'); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f'{doc.page}')
        c.setStrokeColor(RULE); c.setLineWidth(.4); c.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    c.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm, title='Dual-path gated model: design record', author='')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')], onPage=on_pg)])
doc.build(title + story); print('wrote', OUT)
