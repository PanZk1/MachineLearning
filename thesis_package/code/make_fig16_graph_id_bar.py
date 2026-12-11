"""Fig16: test MAE of DCRNN vs Sundial-feature Transformer with / without road graph and node ID
(GO-MO h1_c500_dense, 15 min, test MAE_all, mean +- sd over 3 seeds). Grouped bars, single-column paper figure.
Sources: DCRNN results/resolution_v2 ...; STID results/zoo/gomo__dt15__stid__{none,nid,true,true_nid}__s*.json (test.MAE_all)
        /gomo__dt15__{identity,nid,true,true_nid}__s*.json  (test.MAE_all)
         Sundial+Transformer results/cpiri_graph/h1_c500_dense__{none,none_nid,bias,bias_nid}__rep__s*.json (test_true.MAE_all)
Output: thesis_package/figures/fig16_graph_id_bar.{pdf,png}"""
import glob, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob('/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman*.ttf'): font_manager.fontManager.addfont(f)
P = '/home/pzhou27/project/ML_task'; OUT = f'{P}/thesis_package/figures'
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def runs(pat, key):
    v = np.array([json.load(open(f))[key]['MAE_all'] for f in sorted(glob.glob(pat))]); assert len(v) == 3, pat; return v


CFG = ['No graph\n& no ID', 'Only ID', 'Only graph', 'Graph\n+ ID']
M = {'DCRNN': ('#ec4647', [runs(f'{P}/results/resolution_v2/gomo__dt15__{g}__s?.json', 'test')
                           for g in ('identity', 'nid', 'true', 'true_nid')]),
     'STID': ('#008a17', [runs(f'{P}/results/zoo/gomo__dt15__stid__{g}__s?.json', 'test')
                          for g in ('none', 'nid', 'true', 'true_nid')]),
     'Sundial + Transformer': ('#257de0', [runs(f'{P}/results/cpiri_graph/h1_c500_dense__{g}__rep__s?.json', 'test_true')
                                           for g in ('none', 'none_nid', 'bias', 'bias_nid')])}
fig, ax = plt.subplots(figsize=(3.4, 2.1))  # single column
x, w = np.arange(len(CFG)), 0.27
for i, (name, (col, vs)) in enumerate(M.items()):
    mu, sd = np.array([v.mean() for v in vs]), np.array([v.std(ddof=1) for v in vs])
    xs = x + (i - (len(M) - 1) / 2) * w
    ax.bar(xs, mu, w * 0.92, color=col, label=name, yerr=sd, error_kw=dict(elinewidth=0.6, capsize=1.5, capthick=0.6), zorder=3)
    for xi, m in zip(xs, mu): ax.text(xi, m + 2.0, f'{m:.1f}', ha='center', va='bottom', fontsize=5.5, rotation=90)
    print(name, [f'{m:.2f}+-{s:.2f}' for m, s in zip(mu, sd)])
ax.set_xticks(x, CFG); ax.set_ylabel('Test MAE (veh/h)'); ax.set_ylim(0, 122)
ax.yaxis.grid(True, lw=0.4, color='#dddddd', zorder=0); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(loc='upper right', frameon=False, handlelength=1.2, handletextpad=0.4, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig16_graph_id_bar.{e}', dpi=300)
