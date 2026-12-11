"""Bilingual (Chinese + English) reviewer response PDF: thesis_package/defense/reviewer_response_bilingual.md
+ 3 figures drawn from results/118_review_analysis.json and 119_review_tables.json -> thesis_package/defense/reviewer_response_2026-12-09.pdf
Usage: PYTHONPATH=scratch/pylib .venv/bin/python thesis_package/code/build_reviewer_response.py"""
import os, json, datetime
PKC = os.path.dirname(os.path.abspath(__file__))
src = open(f'{PKC}/build_pdf.py', encoding='utf-8').read()
exec(src[:src.index('# ------------------------------------------------------------------ logic framework diagram')])  # fonts, styles, md(), table()
import numpy as np
from reportlab.lib.utils import ImageReader
ROOT = os.path.abspath(f'{PKC}/../..'); DEF = f'{PK}/defense'; OUT = f'{DEF}/reviewer_response_2026-12-09.pdf'
TMPD = f'{ROOT}/scratch/_review_figs'; os.makedirs(TMPD, exist_ok=True)
FP = font_manager.FontProperties(family=['Droid Sans Fallback', 'DejaVu Sans'])
T119 = json.load(open(f'{ROOT}/results/119_review_tables.json')); M = T119['MAE']; MH = T119['MAE_h']
DOWN = ['down<1h', 'down1-24h', 'down>=1d']; DLAB = ['断线 <1h\ndown <1h', '断线 1–24h\ndown 1–24h', '断线 ≥1d\ndown ≥1d']
C = {'ours': '#c0392b', 'grey': '#9e9e9e', 'blue': '#2e6da4', 'green': '#4a9a5b', 'orange': '#e08a2c', 'purple': '#7d5ba6', 'teal': '#2a9d8f'}


def style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7); ax.grid(axis='y', color='#e5e5e5', lw=.6); ax.set_axisbelow(True)


def fig_gate(p):
    meths = [('fixed global weight', '单一全局权重 / global weight', C['grey']), ('fixed per-detector weight', '每检测器固定权重 / per-detector', C['purple']),
             ('outage-state lookup weight', '按断线状态查表 / state lookup', C['blue']), ('GBDT same features', 'GBDT 同样特征 / same features', C['orange']),
             ('flat fusion', 'flat fusion', C['teal']), ('dual-path gate (ours)', '学习的门控（本模型）/ learned gate (ours)', C['ours'])]
    fig, ax = plt.subplots(figsize=(7.2, 3.1)); x = np.arange(3); w = .13
    for k, (key, lab, col) in enumerate(meths):
        v = [M[key][s] for s in DOWN]; ax.bar(x + (k - 2.5) * w, v, w, color=col, label=lab)
        for xi, vi in zip(x, v): ax.text(xi + (k - 2.5) * w, vi + .6, f'{vi:.1f}', ha='center', fontsize=5.3)
    ax.set_xticks(x); ax.set_xticklabels(DLAB, fontproperties=FP, fontsize=7.5); ax.set_ylim(40, 70); style(ax)
    ax.set_ylabel('MAE (veh/h)', fontsize=7.5); ax.legend(prop=FP, fontsize=6.3, ncol=3, frameon=False, loc='upper left')
    fig.savefig(p, dpi=220, bbox_inches='tight'); plt.close(fig)


def fig_horizon(p):
    hz = [15, 30, 60, 120, 180]; fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=False)
    lines = [('dual-path gate (ours)', '本模型 / ours', C['ours']), ('self only (path A model)', '只用自身历史 / own history', C['blue']),
             ('GBDT same features', 'GBDT', C['orange']), ('profile (calendar)', '日历基线 / calendar', C['grey'])]
    for ax, s, t in zip(axs, ['clean12', 'down1-24h', 'down>=1d'], ['正常 / clean', '断线 1–24h / down 1–24h', '断线 ≥1d / down ≥1d']):
        for key, lab, col in lines: ax.plot(hz, MH[key][s], 'o-', ms=3, lw=1.4, color=col, label=lab)
        ax.set_title(t, fontproperties=FP, fontsize=8); ax.set_xticks(hz); ax.set_xlabel('预测步长 horizon (min)', fontproperties=FP, fontsize=7); style(ax)
    axs[0].set_ylabel('MAE (veh/h)', fontsize=7.5)
    h_, l_ = axs[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, .1, 1, 1))
    fig.legend(h_, l_, prop=FP, fontsize=6.6, ncol=4, frameon=False, loc='lower center'); fig.savefig(p, dpi=220, bbox_inches='tight'); plt.close(fig)


def fig_matched(p):
    fig, ax = plt.subplots(figsize=(7.0, 2.8)); x = np.arange(3); w = .19
    bars = [('ours, complete input (same samples)', '本模型 完整输入 / ours, complete', '#f1a99f'), ('dual-path gate (ours)', '本模型 带断线 / ours, outage', C['ours'])]
    b118 = json.load(open(f'{ROOT}/results/118_review_analysis.json'))['mean']
    bars += [(None, '只用自身历史 完整输入 / own history, complete', '#9fc3e6'), (None, '只用自身历史 带断线 / own history, outage', C['blue'])]
    vals = [[M[bars[0][0]][s] for s in DOWN], [M[bars[1][0]][s] for s in DOWN],
            [b118['self_complete_input'][s] for s in DOWN], [b118['self_only'][s] for s in DOWN]]
    for k, ((_, lab, col), v) in enumerate(zip(bars, vals)):
        ax.bar(x + (k - 1.5) * w, v, w, color=col, label=lab)
        for xi, vi in zip(x, v): ax.text(xi + (k - 1.5) * w, vi + .8, f'{vi:.1f}', ha='center', fontsize=6)
    ax.set_xticks(x); ax.set_xticklabels(DLAB, fontproperties=FP, fontsize=7.5); ax.set_ylim(0, 108); style(ax)
    ax.set_ylabel('MAE (veh/h)', fontsize=7.5); ax.legend(prop=FP, fontsize=6.3, ncol=2, frameon=False, loc='upper left')
    fig.savefig(p, dpi=220, bbox_inches='tight'); plt.close(fig)


def fig_calendar(p):
    """(a) calendar profiles of 4 detectors (weekday vs Sunday) = per-detector baseline;
    (b) one detector down >=1d in the test period: truth, its calendar profile, ours and own-history-only (15 min ahead)."""
    import sys; sys.path.insert(0, f'{ROOT}/scripts'); from gomo_calendar import build_inputs, slice_meta
    import pandas as pd
    S_ = f'{ROOT}/data/gomo/slice_h1_c500_dense'; V = np.load(f'{S_}/flow.npy').astype(np.float32); T, N = V.shape; TR = int(T * .7); ob = V > 0
    cal = build_inputs(V, slice_meta(S_), 'cal')[:, 0, 1:]; dow = np.where(cal[:, 8] > 0, 6, cal[:, 1:8].argmax(1))
    tow = dow * 96 + np.rint(cal[:, 0] * 96).astype(int) % 96; prof = np.zeros((7 * 96, N), np.float32)
    for k in range(7 * 96):
        m = tow[:TR] == k; prof[k] = (V[:TR][m] * ob[:TR][m]).sum(0) / np.maximum(ob[:TR][m].sum(0), 1)
    g = np.load(f'{ROOT}/scratch/review/h1_c500_dense__tf_gate_true_nid__s0.npz'); o = np.load(f'{ROOT}/scratch/review/h1_c500_dense__tf_self_nid__s0.npz')
    tte, lab, yg, ys = g['t_te'], g['te0|lab'], g['te0|y'][:, 0], o['te0|y'][:, 0]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.4), gridspec_kw={'height_ratios': [1, 1.1]}); FPs = FP.copy(); FPs.set_size(6.5)
    lev = prof.mean(0); pick = [int(np.argsort(lev)[int(q * (N - 1))]) for q in (.15, .5, .8, .97)]
    cols = ['#9e9e9e', '#2e6da4', '#4a9a5b', '#c0392b']; hh = np.arange(96) / 4
    for d, c in zip(pick, cols):
        a1.plot(hh, prof[1 * 96:2 * 96, d], color=c, lw=1.3, label=f'#{d}')
        a1.plot(hh, prof[6 * 96:7 * 96, d], color=c, lw=1, ls='--')
    a1.set_xticks([0, 6, 12, 18, 24]); a1.set_xlabel('时刻 hour of day', fontproperties=FP, fontsize=7); a1.set_ylabel('veh/h', fontsize=7)
    a1.set_title('(a) 4 个检测器的日历基线（实线周二，虚线周日）\nper-detector calendar: Tue (solid), Sun (dashed)', fontproperties=FP, fontsize=7.2)
    a1.legend(fontsize=6, frameon=False, title='detector (mean level ↑)', title_fontsize=6, ncol=4, loc='upper left'); a1.set_ylim(0, a1.get_ylim()[1] * 1.15); style(a1)
    cnt = (lab == 4).sum(0); d = int(np.argmax(cnt)); w4 = np.nonzero(lab[:, d] == 4)[0]
    dn = lab[:, d] >= 2; a_ = w4[0]; b_ = w4[0]
    while a_ > 0 and dn[a_ - 1]: a_ -= 1
    while b_ < len(dn) - 1 and dn[b_ + 1]: b_ += 1
    o0, o1 = int(tte[a_]), int(tte[b_])  # whole outage (forecast origins with the input down)
    t0_, t1_ = max(o0 - 96, int(tte[0])), min(o1 + 96, o0 + 5 * 96, T - 1)
    tx = np.arange(t0_, t1_); ts = pd.Timestamp('2024-01-01') + pd.to_timedelta(tx * 15, 'min'); T0 = pd.Timestamp('2024-01-01')
    a2.axvspan(T0 + pd.Timedelta(minutes=15 * o0), T0 + pd.Timedelta(minutes=15 * min(o1, t1_ - 1)), color='#fde2dc', lw=0)
    a2.axvline(T0 + pd.Timedelta(minutes=15 * int(tte[w4[0]])), color='#c0392b', lw=.6, ls=':')
    a2.plot(ts, np.where(V[tx, d] > 0, V[tx, d], np.nan), color='#222222', lw=.8, label='真实 truth')
    a2.plot(ts, prof[tow[tx], d], color='#9e9e9e', lw=1.2, label='该检测器日历基线 its calendar')
    sel = (tte >= t0_) & (tte < t1_ - 1); tsel = pd.Timestamp('2024-01-01') + pd.to_timedelta((tte[sel] + 1) * 15, 'min')
    a2.plot(tsel, ys[sel, d], color='#2e6da4', lw=1, marker='.', ms=2, label='只用自身历史 own history')
    a2.plot(tsel, yg[sel, d], color='#c0392b', lw=1, marker='.', ms=2, label='本模型 ours')
    a2.set_title(f'(b) 检测器 #{d}：阴影 = 断线（输入被遮挡），红色虚线后断线已超过 1 天；预测提前 15 分钟\ndetector #{d}: shaded = outage (input hidden); after the dotted line it has lasted > 1 day; 15-min-ahead forecasts', fontproperties=FP, fontsize=7.2)
    a2.xaxis.set_major_formatter(__import__('matplotlib.dates', fromlist=['x']).DateFormatter('%m-%d %H:%M')); a2.set_ylabel('veh/h', fontsize=7); style(a2)
    a2.legend(prop=FPs, frameon=False, ncol=4, loc='upper left'); a2.set_ylim(0, a2.get_ylim()[1] * 1.25)
    fig.tight_layout(); fig.savefig(p, dpi=220, bbox_inches='tight'); plt.close(fig)
    print('calendar fig detectors', pick, 'down detector', d, 'mean level', [round(float(lev[x])) for x in pick])


FIGS = {'gate': (fig_gate, '图 1  断线期间不同加权方式与基线的 MAE。/ Fig. 1  MAE during outages for different weightings and baselines.', 168),
        'horizon': (fig_horizon, '图 2  按预测步长的 MAE。/ Fig. 2  MAE by forecast horizon.', 170),
        'calendar': (fig_calendar, '图 3  日历基线是逐检测器的：(a) 不同检测器有各自的日历曲线；(b) 一个长时间断线的检测器上，真实值、它自己的日历基线和预测。/ Fig. 3  The calendar baseline is per detector: (a) each detector has its own calendar curve; (b) truth, its own calendar baseline and forecasts on a detector during a long outage.', 160),
        'matched': (fig_matched, '图 4  同一样本上完整输入与带断线的 MAE。/ Fig. 4  MAE on identical samples with complete input vs with the outage.', 165)}
story, buf = [], []; tmp = f'{DEF}/_rr_part.md'


def flush():
    if buf: open(tmp, 'w', encoding='utf-8').write('\n'.join(buf)); story.extend(md(tmp)); buf.clear()


lines = open(f'{DEF}/reviewer_response_bilingual.md', encoding='utf-8').read().split('\n')
for L in lines:
    if L.strip().startswith('[[FIG:'):
        flush(); name = L.strip()[6:-2]; fn, cap, wmm = FIGS[name]; p = f'{TMPD}/{name}.png'; fn(p)
        iw, ih = ImageReader(p).getSize(); w_ = wmm * mm
        story += [KeepTogether([Image(p, w_, w_ * ih / iw), Paragraph(latwrap(cap), S['cap'])]), Spacer(1, 4)]; continue
    buf.append(L)
flush(); os.remove(tmp)

toc = [l[2:] for l in lines if l.startswith('# ')]
title = [Spacer(1, 40 * mm), Paragraph(latwrap('审稿意见逐条回复'), S['title']), Paragraph(latwrap('Response to Reviewer Comments'), S['title']),
         Paragraph(latwrap('缺失输入下的交通预测：双路门控模型（GO-MO 马德里）/ Traffic forecasting under sensor outages: dual-path gated model (GO-MO Madrid)'), S['sub']),
         Spacer(1, 14 * mm)] + [Paragraph(latwrap(t), S['toc']) for t in toc]
title += [Spacer(1, 12 * mm), Paragraph(latwrap(f'生成日期 / Date: {datetime.date.today():%Y-%m-%d}'), S['sub']), PageBreak()]


def on_pg(c, doc):
    c.saveState(); c.setFont('CJK', 7.5); c.setFillColor(INK2)
    if doc.page > 1:
        c.drawString(18 * mm, 10 * mm, '审稿意见回复 /'); c.setFont('LAT', 7.5); c.drawString(18 * mm + 52, 10 * mm, 'Response to reviewer comments'); c.setFont('LAT', 7.5); c.drawRightString(A4[0] - 18 * mm, 10 * mm, f'{doc.page}')
        c.setStrokeColor(RULE); c.setLineWidth(.4); c.line(18 * mm, 13 * mm, A4[0] - 18 * mm, 13 * mm)
    c.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title='审稿意见回复 / Response to Reviewer Comments', author='')
doc.addPageTemplates([PageTemplate('p', [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id='f')], onPage=on_pg)])
doc.build(title + story); print('wrote', OUT)
