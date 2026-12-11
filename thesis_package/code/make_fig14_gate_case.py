"""fig14_gate_by_outage: what the gate does as a sensor stays down (GO-MO, real outages S2, test donors, 3 seeds).
  (a) mean gate g (weight on the neighbour path) by the sensor's state at forecast time, for three graphs.
  (b) inside the same trained model (ours): MAE of path A alone, path B alone and the gated output, + calendar profile.
Reads results/dual/h1_c500_dense__<cfg>__s{0,1,2}.json. Run: .venv/bin/python thesis_package/code/make_fig14_gate_case.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/home/pzhou27/project/ML_task'; FIG = f'{P}/thesis_package/figures'; R = f'{P}/results/dual/h1_c500_dense__'
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.8,
                     'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
INK, GRID = '#191919', '#e6e6e6'
ST = ['clean12', 'gap12', 'down<1h', 'down1-24h', 'down>=1d']
STL = ['input\ncomplete', 'gaps,\nlast step ok', 'down\n< 1 h', 'down\n1–24 h', 'down\n≥ 1 day']
SEEDS = [0, 1, 2]
load = lambda k: [json.load(open(f'{R}{k}__s{s}.json'))['res']['S2'] for s in SEEDS]
x = np.arange(len(ST))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.28))
for ax in (a, b): ax.yaxis.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_xticks(x); ax.set_xticklabels(STL)
G = [('tf_gate_true_nid', 'Road graph (ours)', '#00b894', 'o'), ('tf_gate_euclid_nid', 'Euclidean kNN graph', '#f2a600', 'D'),
     ('tf_gate_shuffle_nid', 'Shuffled edges', '#ec4647', 'X')]
for k, nm, col, mk in G:
    r = load(k); g = np.array([[ri[f'{s}|gate'] for ri in r] for s in ST])
    a.plot(x, g.mean(1), '-', marker=mk, ms=5.5, mec='white', mew=.6, color=col, lw=1.5, zorder=3, label=nm)
    a.vlines(x, g.min(1), g.max(1), color=col, lw=1.2, zorder=2)
ours = load('tf_gate_true_nid'); gv = np.mean([[ri[f'{s}|gate'] for ri in ours] for s in ST], 1)
for i in (0, len(ST) - 1): a.annotate(f'{gv[i]:.2f}', (x[i], gv[i]), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=6.8, color=INK)
a.set_ylim(0, 1); a.set_ylabel('Gate g (weight on neighbour path)')
a.legend(loc='upper left', frameon=False, title='Graph used by path B', title_fontsize=6.5)
a.text(-.13, 1.02, '(a)', transform=a.transAxes, fontweight='bold', color=INK)
B = [('pathA', 'Path A alone (no graph)', '#8a8a8a', 'v', '--'), ('pathB', 'Path B alone (road neighbours)', '#257de0', '^', '--'),
     ('', 'Gated output (ours)', '#00b894', 'o', '-'), ('profile', 'Calendar profile (no input)', '#b5b5b5', 'P', ':')]
for key, nm, col, mk, ls in B:
    v = np.array([[ri[f'{s}|{key}'] if key else ri[s] for ri in ours] for s in ST])
    b.plot(x, v.mean(1), ls=ls, marker=mk, ms=5.5, mec='white', mew=.6, color=col, lw=1.4, zorder=3, label=nm)
    if key == '': yo = v.mean(1)
b.annotate(f'{yo[-1]:.1f}', (x[-1], yo[-1]), xytext=(0, -11), textcoords='offset points', ha='center', fontsize=6.8, color=INK)
b.set_ylabel('MAE (veh/h), next 3 h'); b.set_ylim(32, 88)
b.legend(loc='lower left', frameon=False, handlelength=2.6, title='Same trained model', title_fontsize=6.5)
b.text(-.13, 1.02, '(b)', transform=b.transAxes, fontweight='bold', color=INK)
for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/fig14_gate_by_outage.{ext}')
print('wrote fig14_gate_by_outage')
for key, nm, *_ in B: print(nm, [round(np.mean([ri[f'{s}|{key}'] if key else ri[s] for ri in ours]), 2) for s in ST])
print('gate', [round(v, 3) for v in gv])
