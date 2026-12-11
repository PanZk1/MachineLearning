"""fig13_ablation_by_scenario: which part of the dual-path gated model matters, per input scenario (GO-MO, 3 seeds).
  (a) MAE (veh/h, mean over the 12 horizons = next 3 h) per scenario; markers = seed mean, whiskers = seed min..max.
  (b) paired difference vs ours (same seed, same test windows and masks): config - ours; > 0 means ours is better.
Reads results/dual/h1_c500_dense__<cfg>__s{0,1,2}.json (108 runs). Run: .venv/bin/python thesis_package/code/make_fig13_ablation.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P = '/home/pzhou27/project/ML_task'; FIG = f'{P}/thesis_package/figures'; R = f'{P}/results/dual/h1_c500_dense__'
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7.5, 'legend.fontsize': 6.8,
                     'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
INK, GRID = '#191919', '#e6e6e6'
# fixed model order and the deck's colours (green = ours, orange = Euclidean, red = shuffled, purple = flat, grey = self)
M = [('tf_gate_true_nid', 'Gated, road graph (ours)', '#00b894', 'o'),
     ('tf_gate_euclid_nid', 'Gated, Euclidean kNN graph', '#f2a600', 'D'),
     ('tf_gate_shuffle_nid', 'Gated, shuffled edges', '#ec4647', 'X'),
     ('tf_flat_true_nid', 'Flat fusion (no gate)', '#6a4ce2', 's'),
     ('tf_self_nid', 'No road graph (path A only)', '#8a8a8a', 'v'),
     ('tf_graph_true_nid', 'Road-graph neighbours only', '#257de0', '^'),
     ('profile', 'Calendar profile (no input)', '#b5b5b5', 'P')]
SC = [('S0', 'all', 'Complete input (S0)'), ('S2', 'clean12', 'Real outages: input complete'),
      ('S2', 'gap12', 'Real outages: gaps, last step ok'), ('S2', 'down<1h', 'Real outages: down < 1 h'),
      ('S2', 'down1-24h', 'Real outages: down 1–24 h'), ('S2', 'down>=1d', 'Real outages: down ≥ 1 day')]
SEEDS = [0, 1, 2]
res = {k: [json.load(open(f'{R}{k}__s{s}.json'))['res'] for s in SEEDS] for k, *_ in M if k != 'profile'}
ours = res['tf_gate_true_nid']


def val(k, s, sc, st):
    if k == 'profile': return ours[s][sc][f'{st}|profile']  # calendar profile: deterministic, same windows
    return res[k][s][sc][st]


V = {k: np.array([[val(k, s, sc, st) for s in SEEDS] for sc, st, _ in SC]) for k, *_ in M}  # (scenario, seed)
Dlt = {k: V[k] - V['tf_gate_true_nid'] for k, *_ in M}

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.06))
ny, nm = len(SC), len(M); off = (np.arange(nm) - (nm - 1) / 2) * .11
y0 = np.arange(ny)[::-1]  # first scenario on top
for ax in (a, b):
    for i in range(ny):
        if i % 2 == 0: ax.axhspan(y0[i] - .45, y0[i] + .45, color='#f5f5f5', zorder=0, lw=0)
    ax.xaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
for j, (k, nm_, col, mk) in enumerate(M):
    yy = y0 - off[j]
    for ax, X in ((a, V[k]), (b, Dlt[k])):
        if ax is b and k == 'tf_gate_true_nid': continue
        mu = X.mean(1)
        ax.hlines(yy, X.min(1), X.max(1), color=col, lw=1.2, zorder=2)
        ax.scatter(mu, yy, s=22, marker=mk, color=col, edgecolor='white', linewidth=.6, zorder=3)
a.set_yticks(y0); a.set_yticklabels([l for *_, l in SC]); a.set_ylim(-.6, ny - .4)
a.set_xlabel('MAE (veh/h), next 3 h — lower is better'); a.set_xlim(44, 84)
b.axvline(0, color=INK, lw=.7, zorder=1); b.set_xlabel('ΔMAE vs ours (veh/h), paired by seed — > 0: ours better')
b.set_xlim(-3, 52)
a.text(.01, .995, '(a)', transform=a.transAxes, fontweight='bold', va='top', ha='left', color=INK)
b.text(.01, .995, '(b)', transform=b.transAxes, fontweight='bold', va='top', ha='left', color=INK)
# direct labels for the two headline numbers (down >= 1 day): ours vs own-history-only
iy = ny - 1
for k, dy in (('tf_gate_true_nid', .13), ('tf_self_nid', .13)):
    j = [m[0] for m in M].index(k); a.text(V[k][iy].mean(), y0[iy] - off[j] + dy, f'{V[k][iy].mean():.1f}',
                                          va='bottom', ha='center', fontsize=6.8, color=INK)
j = [m[0] for m in M].index('tf_flat_true_nid')
b.text(Dlt['tf_flat_true_nid'][iy].mean(), y0[iy] - off[j] + .13, f'+{Dlt["tf_flat_true_nid"][iy].mean():.1f}', va='bottom', ha='center', fontsize=6.8, color=INK)
j = [m[0] for m in M].index('tf_self_nid')
b.text(Dlt['tf_self_nid'][iy].mean(), y0[iy] - off[j] + .13, f'+{Dlt["tf_self_nid"][iy].mean():.1f}', va='bottom', ha='center', fontsize=6.8, color=INK)
h = [Line2D([], [], marker=mk, color=col, lw=1.2, ms=5, mec='white', mew=.6, label=nm_) for _, nm_, col, mk in M]
b.legend(handles=h, loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=1, borderpad=.5,
         handlelength=1.6, title='3 seeds: marker = mean,\nbar = min–max', title_fontsize=6.2, fontsize=6.3, bbox_to_anchor=(1.0, .985))
for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/fig13_ablation_by_scenario.{ext}')
print('wrote fig13_ablation_by_scenario')
for (sc, st, l), i in zip(SC, range(ny)):
    print(f'{l:36s}', ' '.join(f'{V[k][i].mean():6.2f}' for k, *_ in M))
