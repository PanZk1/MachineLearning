"""fig23_missing_by_duration: real missing rate split by the length of the outage it belongs to,
for all GO-MO detectors, in-service detectors and the 500-detector slice (Jan-Jun 2024).
bin share = missing_frac x (share of missing time in runs >= lower edge  -  share in runs >= upper edge)  <- results/107_missing_stats.json
Run: .venv/bin/python thesis_package/code/make_fig23_missing.py"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/home/pzhou27/project/ML_task'; FIG = f'{P}/thesis_package/figures'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 6.8,
                     'legend.fontsize': 7, 'axes.edgecolor': '#888888', 'axes.linewidth': .6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'legend.frameon': False})
d = json.load(open(f'{P}/results/107_missing_stats.json'))
EDGE = ['<1h', '>=1h', '>=6h', '>=1d', '>=7d']; LAB = ['<1 h', '1–6 h', '6 h–1 d', '1–7 d', '≥7 d']
POP = [('all', 'All', '#b9c2cf'), ('inservice', 'In service', '#257de0'), ('slice', 'This slice', '#00b894')]
fig, ax = plt.subplots(figsize=(4.6, 2.4)); x = np.arange(len(LAB)); w = .27
for j, (k, nm, col) in enumerate(POP):
    s = d[k]['share_missing_time_in_runs']; m = 100 * d[k]['missing_frac']; c = [s[e] for e in EDGE] + [0]
    v = [m * (c[i] - c[i + 1]) for i in range(len(LAB))]; xs = x + (j - 1) * w
    ax.bar(xs, v, w * .92, color=col, label=nm)
    for xx, vv in zip(xs, v): ax.text(xx, vv + .03, f'{vv:.2f}', ha='center', va='bottom', fontsize=5.6, color='#555555')
ax.set_xticks(x); ax.set_xticklabels(LAB); ax.set_xlabel('Outage length'); ax.set_ylabel('Missing (%)')
ax.yaxis.grid(True, color='#e9e9e9', lw=.6); ax.set_axisbelow(True); ax.set_ylim(0, 2.6)
ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.12), ncol=3)
for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/fig23_missing_by_duration.{ext}')
print('wrote fig23_missing_by_duration')

# ---------------- slice only ----------------
fig, ax = plt.subplots(figsize=(3.6, 2.2)); s = d['slice']['share_missing_time_in_runs']; m = 100 * d['slice']['missing_frac']
c = [s[e] for e in EDGE] + [0]; v = [m * (c[i] - c[i + 1]) for i in range(len(LAB))]
ax.bar(x, v, .6, color='#00b894')
for xx, vv in zip(x, v): ax.text(xx, vv + .015, f'{vv:.2f}', ha='center', va='bottom', fontsize=6.2, color='#555555')
ax.set_xticks(x); ax.set_xticklabels(LAB); ax.set_xlabel('Outage length'); ax.set_ylabel('Missing (%)')
ax.yaxis.grid(True, color='#e9e9e9', lw=.6); ax.set_axisbelow(True); ax.set_ylim(0, .85)
for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/fig23_missing_slice.{ext}')
print('wrote fig23_missing_slice')

# ---------------- this slice vs PEMS04 / PEMS08 (run lengths computed here; GO-MO = 107 quality rule, PEMS = value 0) ----------------
import sys; sys.path.insert(0, f'{P}/scripts'); import stdata


def by_len(B, base):
    out = np.zeros(5); E = [60, 360, 1440, 10080]
    for j in range(B.shape[1]):
        b = np.r_[0, B[:, j].astype(np.int8), 0]; dd = np.diff(b); s, e = np.nonzero(dd == 1)[0], np.nonzero(dd == -1)[0]
        np.add.at(out, np.searchsorted(E, (e - s) * base, side='right'), e - s)
    return 100 * out / B.size


SER = [('GO-MO slice', by_len(np.load(f'{P}/data/gomo/slice_h1_c500_dense/realmask_bank.npz')['bad_slice'], 15), '#00b894'),
       ('PEMS04', by_len(stdata.load_raw('PEMS04')[0] == 0, 5), '#257de0'), ('PEMS08', by_len(stdata.load_raw('PEMS08')[0] == 0, 5), '#f2a600')]
fig, ax = plt.subplots(figsize=(4.6, 2.3))
for j, (nm, v, col) in enumerate(SER):
    xs = x + (j - 1) * w; ax.bar(xs, v, w * .92, color=col, label=nm)
    for xx, vv in zip(xs, v):
        if vv >= .005: ax.text(xx, vv + .015, f'{vv:.2f}', ha='center', va='bottom', fontsize=5.6, color='#555555')
ax.set_xticks(x); ax.set_xticklabels(LAB); ax.set_xlabel('Outage length'); ax.set_ylabel('Missing (%)')
ax.yaxis.grid(True, color='#e9e9e9', lw=.6); ax.set_axisbelow(True); ax.set_ylim(0, 1.0)
ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.12), ncol=3)
for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/fig23_missing_datasets.{ext}')
print('wrote fig23_missing_datasets', {nm: [round(t, 3) for t in v] + [round(v.sum(), 2)] for nm, v, _ in SER})
