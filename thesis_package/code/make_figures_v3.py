"""Figures for the v3 framing (missing-input forecasting + data ablation), read straight from result files.
  fig10_missing_input_dual_gate : results/111_dual_summary.json (108 runs)
  fig11_data_ablation           : results/110_data_ablation_gomo.json
  fig11b_data_ablation_missing  : results/115_data_ablation_missing_gomo.json (real outages on the input)
Run: .venv/bin/python thesis_package/code/make_figures_v3.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/home/pzhou27/project/ML_task'; FIG = f'{P}/thesis_package/figures'
C = dict(none='#8a8a8a', nid='#f47230', graph='#257de0', graph_nid='#00b894', aug='#6a4ce2', geo='#f2a600', dcrnn='#ec4647',
         ink='#191919', grid='#e6e6e6', prof='#c9c9c9')
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'legend.frameon': False})


def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/{name}.{ext}')
    plt.close(fig); print('wrote', name)


# ---------------- fig10 ----------------
S = json.load(open(f'{P}/results/111_dual_summary.json')); T = S['table']
ST = ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']
STL = ['input\ncomplete', 'gaps,\nlast ok', 'down\n<1 h', 'down\n1–24 h', 'down\n≥1 day']
M = [('profile', 'calendar profile (no input)', C['prof']), ('tf_self', 'own history only (no graph)', C['none']),
     ('graph_true', 'road-graph neighbours only', C['graph']), ('tf_flat_true', 'both, mixed in one model', C['aug']),
     ('tf_gate_true', 'both, gated (ours)', C['graph_nid'])]
M = [m for m in M if m[0] in T]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.2, 2.9), gridspec_kw=dict(width_ratios=[2.3, 1.1, 1.1], wspace=.32))
x = np.arange(len(ST)); w = .8 / len(M)
for j, (k, nm, col) in enumerate(M):
    v = [T[k][f'S2|{s}']['mean'] for s in ST]; e = [T[k][f'S2|{s}'].get('sd', 0) for s in ST]
    a.bar(x + (j - (len(M) - 1) / 2) * w, v, w * .92, yerr=e, color=col, label=nm, ecolor='#444444', capsize=1.2, error_kw=dict(lw=.5))
a.set_xticks(x); a.set_xticklabels(STL); a.set_ylabel('MAE (veh/h), next 3 h'); a.yaxis.grid(True, color=C['grid'], lw=.6); a.set_axisbelow(True)
if 'counts' in T: a.set_xticklabels([f'{l}\nn={T["counts"].get("S2|" + s, 0) // 1000}k' for l, s in zip(STL, ST)])
a.set_title('(a) real outages (test donors, 3 seeds): error by sensor state'); a.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.3), fontsize=6.3)
G = [('tf_gate_true', 'road graph', C['graph_nid']), ('tf_gate_euclid', 'straight-line kNN', C['geo']), ('tf_gate_shuffle', 'shuffled edges', C['dcrnn'])]
for k, nm, col in G:
    if k in T and T[k].get('gate'): b.plot(x, [T[k]['gate'][s] for s in ST], 'o-', color=col, label=nm, ms=3, lw=1.2)
b.set_xticks(x); b.set_xticklabels(STL, fontsize=6); b.set_ylim(0, 1); b.set_ylabel('gate g (weight on neighbour path)')
b.yaxis.grid(True, color=C['grid'], lw=.6); b.set_title('(b) the gate trusts neighbours\nwhen the sensor is down'); b.legend(fontsize=6)
sc = [('S0', 'all', 'no\noutage'), ('S1_0.3', 'all', '30%\nrandom'), ('S2', 'all', 'real\noutages')]
x2 = np.arange(len(sc)); M2 = [m for m in M if m[0] != 'profile']; w2 = .8 / len(M2)
for j, (k, nm, col) in enumerate(M2):
    c.bar(x2 + (j - (len(M2) - 1) / 2) * w2, [T[k][f'{s}|{t}']['mean'] for s, t, _ in sc], w2 * .92, color=col)
lo = min(T[k][f'{s}|{t}']['mean'] for k, *_ in M2 for s, t, _ in sc); hi = max(T[k][f'{s}|{t}']['mean'] for k, *_ in M2 for s, t, _ in sc)
c.set_ylim(lo - 3, hi + 2); c.set_xticks(x2); c.set_xticklabels([l for *_, l in sc]); c.yaxis.grid(True, color=C['grid'], lw=.6); c.set_axisbelow(True)
c.set_title('(c) all sensors, three scenarios'); c.set_ylabel('MAE (veh/h)')
save(fig, 'fig10_missing_input_dual_gate')

# ---------------- fig11 ----------------
D = json.load(open(f'{P}/results/110_data_ablation_gomo.json'))
rows = [('AR_own+day', 'Yesterday'), ('AR_own+week', 'Last week'), ('AR_own+occ', 'Occupancy'), ('AR_own+speed', 'Speed'),
        ('AR_own+graph', 'Road graph'), ('AR_own+wx_now', 'Weather, now'), ('AR_own+wx_fcst', 'Weather, next 3 h'), ('AR_cheap', 'Combined')]
fig, ax = plt.subplots(figsize=(3.6, 2.5)); y = np.arange(len(rows))[::-1]
for yy, (k, nm) in zip(y, rows):
    d = D[k]['delta_vs_AR_own']; col = C['graph_nid'] if d['ci'][1] < 0 else (C['dcrnn'] if d['ci'][0] > 0 else C['none'])
    ax.barh(yy, d['mean'], .62, color=col)
    ax.errorbar(d['mean'], yy, xerr=[[d['mean'] - d['ci'][0]], [d['ci'][1] - d['mean']]], fmt='none', ecolor='#444', capsize=1.8, lw=.6)
    ax.text(d['ci'][0] - .06 if d['mean'] < 0 else d['ci'][1] + .06, yy, f"{d['mean']:+.2f}".replace('-', '−'), va='center',
            ha='right' if d['mean'] < 0 else 'left', fontsize=6.3, color='#555555')
ax.axvline(0, color='#444', lw=.6); ax.set_yticks(y); ax.set_yticklabels([nm for _, nm in rows]); ax.set_xlim(-2.75, .75)
ax.set_xlabel('ΔMAE (veh/h)'); ax.xaxis.grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
save(fig, 'fig11_data_ablation')
cap = (f"Effect of adding one data source to an own-history forecaster on GO-MO (complete input, no outages). Baseline: per-detector "
       f"ridge regression on the last 12 own readings (3 h) after removing the calendar profile, MAE {D['AR_own']['MAE_all']:.1f} veh/h "
       f"over the next 3 h. Bars: change in MAE when one source is added; error bars: 95% bootstrap CI over detectors. "
       f"Green: significantly better; red: significantly worse; grey: not significant. Yesterday / Last week: own reading at the same "
       f"time one day / one week earlier. Speed is available for 7.8% of readings. Weather, next 3 h uses observed weather as a perfect "
       f"forecast. Combined: yesterday + last week + occupancy.")
open(f'{FIG}/fig11_data_ablation_caption.txt', 'w').write(cap + '\n'); print(cap)

# ---------------- fig11b: same ablation with real outages on the input (115) ----------------
import os
if os.path.exists(f'{P}/results/115_data_ablation_missing_gomo.json'):
    D2 = json.load(open(f'{P}/results/115_data_ablation_missing_gomo.json'))['models']
    rows2 = rows[:4] + [('AR_own+graph', 'Road graph'), ('AR_own+wx_now', 'Weather, now'), ('AR_own+wx_fcst', 'Weather, next 3 h'),
                        ('AR_cheap', 'Combined'), ('AR_cheap+graph', 'Combined + road graph')]
    rows2 = [r for r in rows2 if r[0] in D2]
    PAN = [('clean12', 'Input complete'), ('down<1h', 'Sensor down < 1 h'), ('down1-24h', 'Sensor down 1–24 h'), ('down>=1d', 'Sensor down ≥ 1 day')]
    fig, axs = plt.subplots(1, len(PAN), figsize=(10.4, 2.8), sharey=True, gridspec_kw=dict(wspace=.12)); y = np.arange(len(rows2))[::-1]
    for ax, (s, ttl) in zip(axs, PAN):
        lo, hi = 0, 0
        for yy, (k, nm) in zip(y, rows2):
            d = D2[k][s]['delta_vs_AR_own']; col = C['graph_nid'] if d['ci'][1] < 0 else (C['dcrnn'] if d['ci'][0] > 0 else C['none'])
            ax.barh(yy, d['mean'], .62, color=col)
            ax.errorbar(d['mean'], yy, xerr=[[d['mean'] - d['ci'][0]], [d['ci'][1] - d['mean']]], fmt='none', ecolor='#444', capsize=1.8, lw=.6)
            lo, hi = min(lo, d['ci'][0]), max(hi, d['ci'][1])
        span = hi - lo; pad = .04 * span
        for yy, (k, nm) in zip(y, rows2):
            d = D2[k][s]['delta_vs_AR_own']
            ax.text(d['ci'][0] - pad if d['mean'] < 0 else d['ci'][1] + pad, yy, f"{d['mean']:+.1f}".replace('-', '−'), va='center',
                    ha='right' if d['mean'] < 0 else 'left', fontsize=6, color='#555555')
        ax.set_xlim(lo - .28 * span, hi + .22 * span)
        b = D2['AR_own'][s]; ax.set_title(f"{ttl}\nbaseline MAE {b["MAE"]:.1f}\n{100 * b['count'] / D2['AR_own']['all']['count']:.1f}% of test readings")
        ax.axvline(0, color='#444', lw=.6); ax.set_xlabel('ΔMAE (veh/h)'); ax.xaxis.grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    axs[0].set_yticks(y); axs[0].set_yticklabels([nm for _, nm in rows2])
    save(fig, 'fig11b_data_ablation_missing')
    cap2 = ("Effect of adding one data source to an own-history forecaster on GO-MO when the input has real outages. Inputs are masked "
            "with real GO-MO outage patterns (the 108 donor masks; fitted on training donors, scored on three test-donor assignments); "
            "the target is always the true reading. Baseline: ridge regression on the last 12 own readings (3 h) after removing the "
            "calendar profile, with availability flags and outage age; per-detector model when the current reading is available, one "
            "pooled model when it is missing. Panels: the detector's state at forecast time. Bars: change in MAE over the next 3 h; "
            "error bars: 95% bootstrap CI over detectors; x scales differ between panels. Green: significantly better; red: significantly worse; grey: not "
            "significant. Occupancy and speed come from the same detector and go missing with it; weather and road-graph neighbours "
            "do not. Yesterday / Last week: own reading at the same time one day / one week earlier, if available. Weather, next 3 h "
            "uses observed weather as a perfect forecast. Road graph: mean residual of available upstream and downstream neighbours "
            "over the last hour. Combined: yesterday + last week + occupancy.")
    open(f'{FIG}/fig11b_data_ablation_missing_caption.txt', 'w').write(cap2 + '\n'); print(cap2)
