"""fig15_outage_case: one real-outage case, chosen by rule (median gain, not the best).
Candidates: scripts/114_case_candidates.py (donor outage of 24-96 h inside the test period, donor clean the day before,
  own target >= 95% present).
Forecasts: scripts/114_case_hook.py run inside 108 (seed 0) for the gated model and the no-road-graph (path A only) model
  -> results/case/case_<RUN>_te<MS>.npz.
Selection: for every candidate, MAE over all 12 horizons on forecasts whose target falls inside the outage; gain =
  MAE(path A only model) - MAE(gated). The candidate with the MEDIAN gain is plotted (ties: the lower one).
Plot: 1-h-ahead forecasts (horizon 4 = 60 min) against the target time, from 1 day before to 1 day after the outage.
Run: .venv/bin/python thesis_package/code/make_fig15_case.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
P = '/home/pzhou27/project/ML_task'; FIG = f'{P}/thesis_package/figures'; C = f'{P}/results/case'
GATE, SELF = 'h1_c500_dense__tf_gate_true_nid__s0', 'h1_c500_dense__tf_self_nid__s0'
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8,
                     'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
INK, GRID, H1 = '#191919', '#e6e6e6', 3  # horizon index 3 = 60 min ahead
T0 = np.datetime64('2024-01-01T00:00')
when = lambda steps: T0 + np.asarray(steps).astype('timedelta64[m]') * 15

rows = []
for ms in (0, 1, 2):
    cand = json.load(open(f'{C}/cand_te{ms}.json'))
    if not cand: continue
    g, s = np.load(f'{C}/case_{GATE}_te{ms}.npz'), np.load(f'{C}/case_{SELF}_te{ms}.npz')
    assert (g['t'] == s['t']).all()
    sens = list(g['sensors']); tt = g['t'].astype(int)[:, None] + np.arange(1, 13)[None]  # (W, 12) target steps
    for c in cand:
        j = sens.index(c['sensor']); m = (tt >= c['start']) & (tt < c['end']) & (g['Y'][:, :, j] > 0)
        eg = np.abs(g['y'][:, :, j] - g['Y'][:, :, j])[m].mean(); es = np.abs(s['y'][:, :, j] - s['Y'][:, :, j])[m].mean()
        ep = np.abs(g['prof'][:, :, j] - g['Y'][:, :, j])[m].mean()
        rows.append(dict(c, ms=ms, j=j, mae_gate=float(eg), mae_self=float(es), mae_prof=float(ep), gain=float(es - eg)))
rows.sort(key=lambda r: r['gain']); pick = rows[(len(rows) - 1) // 2]
json.dump(dict(candidates=rows, picked=pick), open(f'{C}/fig15_selection.json', 'w'), indent=1)
print(f'{len(rows)} candidates, gains (veh/h):', [round(r['gain'], 1) for r in rows])
print('picked', pick)

ms, j = pick['ms'], pick['j']
g, s = np.load(f'{C}/case_{GATE}_te{ms}.npz'), np.load(f'{C}/case_{SELF}_te{ms}.npz')
tg = g['t'].astype(int) + H1 + 1  # target step of the 60-min forecast
win = (tg >= pick['start'] - 96) & (tg < pick['end'] + 96); x = when(tg[win])
Y, yg, ys, pr, gg = (a[win, H1, j] for a in (g['Y'], g['y'], s['y'], g['prof'], g['g']))
Y = np.where(Y > 0, Y, np.nan)
fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.1], hspace=.08))
xs, xe = when(pick['start']), when(pick['end'])
for ax in (a, b):
    ax.axvspan(xs, xe, color='#fde7d9', lw=0, zorder=0); ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
a.plot(x, pr, ':', color='#9a9a9a', lw=1.3, label='Calendar profile')
a.plot(x, ys, '--', color='#6b7480', lw=1.3, label='Path A only')
a.plot(x, yg, '-', color='#00b894', lw=1.6, label='Gated (ours)')
a.plot(x, Y, '-', color=INK, lw=1.0, label='True flow')
a.fill_between([], [], color='#fde7d9', lw=0, label='Outage')
a.set_ylabel('Flow (veh/h)'); a.set_ylim(0, a.get_ylim()[1] * 1.15)
a.legend(loc='upper center', bbox_to_anchor=(.5, 1.14), frameon=False, ncol=5, columnspacing=1.2, handlelength=2.2)
b.plot(x, gg, '-', color='#00b894', lw=1.5); b.set_ylim(0, 1); b.set_yticks([0, .5, 1]); b.set_ylabel('Gate $g$')
b.xaxis.set_major_locator(mdates.DayLocator()); b.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
a.text(-.095, 1.0, '(a)', transform=a.transAxes, fontweight='bold', color=INK); b.text(-.095, 1.06, '(b)', transform=b.transAxes, fontweight='bold', color=INK)
cap = (f"Real-outage case: detector #{pick['sensor']} of 500 offline for {pick['hours']:.0f} h (shaded; its inputs hidden). "
       f"(a) 1-h-ahead forecasts against the target time. MAE during the outage (veh/h): gated (ours) {pick['mae_gate']:.0f}, "
       f"path A only (no road graph) {pick['mae_self']:.0f}, calendar profile {pick['mae_prof']:.0f}. "
       f"(b) Gate $g$, the weight on the road-neighbour path at the 60-min horizon. "
       f"Test donor mask {ms}, seed 0; chosen as the median-gain case of {len(rows)} outages of 24-96 h with normal data the day before.")
open(f'{FIG}/fig15_outage_case_caption.txt', 'w').write(cap + '\n'); print(cap)
for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/fig15_outage_case.{ext}')
print('wrote fig15_outage_case')
