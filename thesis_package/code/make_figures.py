"""Build every argument figure + table of the thesis package from the raw result files (no numbers typed by hand).
Re-run any time:  .venv/bin/python thesis_package/code/make_figures.py
Figures that depend on still-running jobs (82 nid / true_nid) are drawn with what exists and say so in the panel.
Outputs: thesis_package/figures/*.pdf|png, thesis_package/tables/*.csv, thesis_package/figures/_status.json"""
import os, json, glob, numpy as np, pandas as pd
import matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

P = '/home/pzhou27/project/ML_task'; R = f'{P}/results'; OUT = f'{P}/thesis_package'
FIG, TAB = f'{OUT}/figures', f'{OUT}/tables'; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
STATUS = {}

# ---- one colour per ENTITY, fixed across all figures (categorical slots of the validated reference palette) ----
C = dict(none='#8a8a8a', nid='#f47230', graph='#257de0', graph_nid='#00b894', aug='#6a4ce2', geo='#f2a600',
         dcrnn='#ec4647', data='#ee7fac', ink='#191919', ink2='#666666', grid='#e6e6e6')
DS_C = {'PEMS04': '#257de0', 'PEMS08': '#f47230', 'gomo': '#00b894'}
DS_NAME = {'PEMS04': 'PEMS04 (freeway)', 'PEMS08': 'PEMS08 (freeway)', 'gomo': 'GO-MO Madrid (urban)'}
DIV = LinearSegmentedColormap.from_list('div', ['#ec4647', '#efefef', '#257de0'])  # red = graph hurts, blue = helps
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.edgecolor': '#999999', 'axes.linewidth': .6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919',
                     'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 300, 'legend.frameon': False})


def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/{name}.{ext}')
    plt.close(fig); print('wrote', name)


def bars(ax, labels, vals, cols, err=None, fmt='{:.1f}', ylim=None):
    x = np.arange(len(vals)); ax.bar(x, vals, .62, color=cols, yerr=err, ecolor='#444444', capsize=2, error_kw=dict(lw=.7))
    for i, v in enumerate(vals): ax.text(i, v + (ylim[1] - ylim[0]) * .015 if ylim else v, fmt.format(v), ha='center', va='bottom', fontsize=6.5, color=C['ink'])
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.yaxis.grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)
    if ylim: ax.set_ylim(*ylim)


# =================================================================================================================
# FIG 1  (C1) forecasting: graph == node identity, and graph is fragile.   source: results/cpiri_graph/*__s0.json
# =================================================================================================================
V1 = ['none', 'none_nid', 'bias', 'bias_nid', 'bias_aug']; S1 = [0, 1, 2]
cg = {v: [json.load(open(f'{R}/cpiri_graph/h1_c500_dense__{v}__rep__s{s}.json')) for s in S1] for v in V1}
ms = lambda xs: (float(np.mean(xs)), float(np.std(xs)))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1.9], wspace=.38))
lab = ['no graph, no ID', 'node ID only', 'road graph only', 'graph + node ID', 'graph + corrupt-aug']
st1 = [ms([r['test_true']['MAE_all'] for r in cg[v]]) for v in V1]; vals = [m for m, _ in st1]; sds = [s for _, s in st1]
cl = [C['none'], C['nid'], C['graph'], C['graph_nid'], C['aug']]; yy = np.arange(len(vals))[::-1]
a.hlines(yy, 61, vals, color=cl, lw=2); a.errorbar(vals, yy, xerr=sds, fmt='none', ecolor='#444444', capsize=2, lw=.7, zorder=4)
a.scatter(vals, yy, s=40, color=cl, zorder=3, edgecolor='white', lw=1)
for v, sd, y in zip(vals, sds, yy): a.text(v + sd + .12, y, f'{v:.2f}±{sd:.2f}', va='center', fontsize=6.2)
a.set_yticks(yy); a.set_yticklabels(lab); a.set_xlim(61, 66.2); a.xaxis.grid(True, color=C['grid'], lw=.6); a.set_axisbelow(True)
a.set_xlabel('test MAE (veh/h), 12 steps, 3 seeds'); a.set_title('(a) graph ≈ node ID')
kinds = ['del', 'adddist', 'rev', 'swap', 'mix']; xk = np.arange(len(kinds)); w = .16
rows = []
B1 = [('none', 'no graph', C['none']), ('bias', 'road graph', C['graph']), ('bias_nid', 'graph + node ID', C['graph_nid']),
      ('bias_aug', 'graph + corrupt-aug', C['aug'])]
for j, (v, nm, col) in enumerate(B1):
    st_ = [ms([r['graphs'][f'{k}:0.2']['model'] for r in cg[v]]) for k in kinds]
    b.bar(xk + (j - 2) * w, [m for m, _ in st_], w * .92, yerr=[s for _, s in st_], color=col, label=nm, ecolor='#444444', capsize=1.5, error_kw=dict(lw=.6))
    rows += [dict(model=nm, corruption=k, p=0.2, mae=m, sd=s_, seeds=3) for k, (m, s_) in zip(kinds, st_)]
yd = [cg['bias'][0]['graphs'][f'{k}:0.2']['dcrnn'] for k in kinds]; b.bar(xk + 2 * w, yd, w * .92, color=C['dcrnn'], label='DCRNN (graph)')
rows += [dict(model='DCRNN', corruption=k, p=0.2, mae=m, sd=np.nan, seeds=1) for k, m in zip(kinds, yd)]
b.axhline(vals[0], color=C['none'], lw=.8, ls='--')
b.set_xticks(xk); b.set_xticklabels(['delete', 'add near', 'reverse', 'swap', 'mix']); b.set_ylabel('test MAE under 20 % graph error')
b.set_title('(b) 20 % graph error: worse than no graph (dashed)'); b.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.12))
b.yaxis.grid(True, color=C['grid'], lw=.6); b.set_axisbelow(True)
save(fig, 'fig1_forecast_identity_and_fragility')
pd.DataFrame(rows).to_csv(f'{TAB}/fig1b_corruption.csv', index=False)
pd.DataFrame(dict(variant=lab, mae=vals, sd=sds, seeds=3)).to_csv(f'{TAB}/fig1a_ablation.csv', index=False)
STATUS['fig1'] = '3 seeds (rep runs); DCRNN reference bars = single checkpoint'

# =================================================================================================================
# FIG 2  (C1) graph gain vs sampling interval, and how much of it is node identity.  source: results/resolution_v2
# =================================================================================================================
recs = []
for f in glob.glob(f'{R}/resolution_v2/*.json'):
    ds_, dt_, g_, s_ = os.path.basename(f)[:-5].split('__')  # graph key from the FILE NAME: RESID runs store graph='identity' etc. too
    if ds_ not in DS_NAME: continue                              # other slices (gomo_h1_hwy, urb, ...) are not part of Fig 2
    j = json.load(open(f)); recs.append(dict(ds=ds_, dt=int(dt_[2:]), g=g_, s=int(s_[1:]), mae=j['test']['MAE_all'], mae1=j['test']['MAE@1']))
df = pd.DataFrame(recs); df.to_csv(f'{TAB}/fig2_resolution_runs.csv', index=False)
piv = df.pivot_table(index=['ds', 'dt', 's'], columns='g', values='mae')
COMP = [('identity', 'true', 'total: no graph -> graph (identity confounded)', C['graph'], '-'),
        ('identity', 'nid', 'node ID only: no graph -> node ID', C['nid'], '--'),
        ('nid', 'true_nid', 'graph beyond ID: node ID -> graph + ID', C['graph_nid'], '-')]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True); have = []
for ax, ds in zip(axs, ['PEMS04', 'PEMS08', 'gomo']):
    for a_, b_, nm, col, ls in COMP:
        if a_ not in piv or b_ not in piv: continue
        sub = piv.loc[ds][[a_, b_]].dropna(); sub = sub.groupby(level='dt').filter(lambda x: len(x) == 3)
        if sub.empty: continue
        g = ((sub[a_] - sub[b_]) / sub[a_] * 100).groupby(level='dt'); m, sd = g.mean(), g.std(ddof=0)
        ax.errorbar(m.index, m.values, yerr=sd.values, color=col, ls=ls, lw=2, marker='o', ms=4, capsize=2, label=nm); have.append((ds, b_, list(m.index)))
    ax.axhline(0, color='#999999', lw=.6); ax.set_xscale('log'); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([5, 15, 30, 60]); ax.set_xticklabels(['5', '15', '30', '60']); ax.set_xlim(4, 75)
    ax.set_title(DS_NAME[ds]); ax.set_xlabel('sampling interval (min)'); ax.yaxis.grid(True, color=C['grid'], lw=.6)
axs[0].set_ylabel('MAE reduction (%), 3 seeds'); h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(.5, -.12))
if not any(b_ == 'true_nid' for _, b_, _ in have):
    fig.text(.5, 1.0, 'node-ID runs (82 nid / true_nid) still training - green/orange curves appear on re-run', ha='center', fontsize=7, color=C['dcrnn'])
save(fig, 'fig2_resolution_graph_vs_identity'); STATUS['fig2'] = sorted({b_ for _, b_, _ in have})

# =================================================================================================================
# FIG 3  (C1) where the gain lives: regime / period / horizon.  source: results/84_scenario_eval.json
# =================================================================================================================
sc = json.load(open(f'{R}/84_scenario_eval.json'))
order = ['PEMS04|5', 'PEMS04|15', 'PEMS04|30', 'PEMS04|60', 'PEMS08|5', 'PEMS08|15', 'PEMS08|30', 'PEMS08|60', 'gomo|15', 'gomo|30', 'gomo|60']
cols = [c for c in order if c in sc]
rown = ['all', 'recurrent', 'deviating', 'non-recurrent (top10%)', 'wkday peak', 'wkday off-peak', 'weekend', 'h: step 1', 'h: step 12']
rowl = ['all', 'recurrent (dev. ≤ p50)', 'deviating (p50-p90)', 'non-recurrent (> p90)', 'weekday peak', 'weekday off-peak', 'weekend', 'horizon: step 1', 'horizon: step 12']


def gain_of(st, pair):
    if 'strata' not in st: return None
    r = st['strata']
    k = f'gain {pair[0]}->{pair[1]}'
    if k in next(iter(r.values())): return {n: 100 * r[n][k][0] for n in r}
    if pair == ('identity', 'true') and 'gain' in next(iter(r.values())): return {n: 100 * r[n]['gain'] for n in r}
    return None


panels = [(p, t) for p, t in [(('identity', 'true'), '(a) total gain: no graph -> graph'), (('nid', 'true_nid'), '(b) graph beyond node ID')]
          if all(gain_of(sc[c], p) for c in cols)]
fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.0), squeeze=False); axs = axs[0]; tab = {}
for ax, (pair, title) in zip(axs, panels):
    M = np.array([[gain_of(sc[c], pair).get(r, np.nan) for c in cols] for r in rown]); tab[title] = M
    im = ax.imshow(M, cmap=DIV, vmin=-50, vmax=50, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=5.8, color=C['ink'])
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.split('|')[1] + "'" for c in cols], fontsize=6.5)
    for ds_, xc in [('PEMS04', 1.5), ('PEMS08', 5.5), ('GO-MO', 9)]: ax.text(xc, len(rown) + .55, ds_, ha='center', va='top', fontsize=7, color=C['ink'])
    ax.set_yticks(range(len(rown))); ax.set_yticklabels(rowl if ax is axs[0] else []); ax.set_title(title)
    for x in [3.5, 7.5]: ax.axvline(x, color='white', lw=2)
    for y in [0.5, 3.5, 6.5]: ax.axhline(y, color='white', lw=2)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=list(axs), fraction=.025, pad=.02); cb.set_label('MAE reduction (%)  (red = graph hurts)'); cb.outline.set_visible(False)
save(fig, 'fig3_scenario_heatmap')
for t, M in tab.items(): pd.DataFrame(M, index=rowl, columns=cols).round(2).to_csv(f'{TAB}/fig3_{t[1]}_scenario.csv')
STATUS['fig3'] = [t for _, t in panels]

# =================================================================================================================
# FIG 4  (C2) the directed graph is not identifiable from 15-min data; the map geometry is.  source: 90 / 91 json
# =================================================================================================================
d90 = json.load(open(f'{R}/90_dir_feasibility_h1_c500_dense.json')); d91 = json.load(open(f'{R}/91_dir_tiebreak_h1_c500_dense.json'))
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.6, 2.6), gridspec_kw=dict(width_ratios=[1, 1.2, 1], wspace=.45))
nm = ['flow', 'occupancy']; xs = np.arange(2); w = .36
for j, (key, lbl, col) in enumerate([('E1_auc_corr0_vs_all', 'vs all non-edges', C['graph']), ('E1_auc_corr0_vs_distmatched', 'vs distance-matched', C['geo'])]):
    v = [d90['flow'][key], d90['occ'][key]]; a.bar(xs + (j - .5) * w, v, w * .92, color=col, label=lbl)
    for x, y in zip(xs + (j - .5) * w, v): a.text(x, y + .005, f'{y:.2f}', ha='center', fontsize=6.5)
a.axhline(.5, color='#999999', lw=.7, ls='--'); a.set_ylim(.45, .78); a.set_xticks(xs); a.set_xticklabels(nm)
a.set_ylabel('AUC'); a.set_title('(a) does an edge exist?'); a.set_ylim(.45, .82); a.legend(loc='upper right')
hops = [1, 2, 3, 5, 8]
for key, lbl, col in [('flow', 'flow', C['graph']), ('occ', 'occupancy', C['nid'])]:
    b.plot(hops, [d90[key][f'E3_hop{h}_dir_acc_lag1'] for h in hops], marker='o', ms=4, lw=2, color=col, label=lbl)
b.axhline(.5, color='#999999', lw=.7, ls='--'); b.text(8, .505, 'chance', ha='right', fontsize=6.5, color=C['ink2'])
b.set_xlabel('directed hops between sensors'); b.set_ylabel('direction accuracy'); b.set_ylim(.45, .66); b.set_xticks(hops)
tt = d90['travel_time_s_at_30kmh_q10_50_90']
b.set_title(f'(b) which way? (edge ~{tt[1]:.0f} s, sample {d90["sampling_s"]} s)'); b.legend(loc='upper right')
lab = ['map\ngeometry', 'data\ncorr', 'data\nlead-lag']
v = [d91['rule']['all'], d91['data_corr_flow']['all'], max(d91['data_lag_flow']['all'], d91['data_lag_occ']['all'])]
bars(c, lab, v, [C['geo'], C['data'], C['data']], fmt='{:.2f}', ylim=(.45, 1.0)); c.axhline(.5, color='#999999', lw=.7, ls='--')
c.set_ylabel('accuracy'); c.set_title(f'(c) side of road ({d91["n_labelled_twoway"]} sensors)')
save(fig, 'fig4_direction_identifiability')

# =================================================================================================================
# FIG 5  (C1/C3) broken-sensor reconstruction: graph adds ~0 over geometry and collapses under a wrong graph.  source: 75
# =================================================================================================================
r75 = json.load(open(f'{R}/75_recon_summary_h1_c500_dense.json'))
mods = [('geo', 'geometry', C['geo']), ('data', 'data corr', C['data']), ('graph', 'road graph', C['graph']), ('all', 'all features', '#008a17'),
        ('graph_aug', 'graph + aug', C['aug'])]
fig, ax = plt.subplots(figsize=(4.6, 2.4)); conds = ['clean', 'del:0.2', 'rev:0.2', 'mix:0.2']; xs = np.arange(len(conds)); w = .16
for j, (k, lbl, col) in enumerate(mods):
    y = [r75['table2'][k][c] for c in conds]; ax.bar(xs + (j - 2) * w, y, w * .92, color=col, label=lbl)
ax.set_yscale('log'); ax.set_yticks([60, 80, 100, 150, 200]); ax.set_yticklabels(['60', '80', '100', '150', '200'])
ax.set_xticks(xs); ax.set_xticklabels(['true graph', '20 % deleted', '20 % reversed', '20 % mixed']); ax.set_ylabel('masked-sensor MAE (log)')
ax.set_title('Broken-sensor reconstruction (30 % masked, 3 seeds)'); ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(.5, -.14))
ax.yaxis.grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)
save(fig, 'fig5_recon_fragility')
pd.DataFrame({k: r75['table2'][k] for k, _, _ in mods}).T.round(2).to_csv(f'{TAB}/fig5_recon_table2.csv')
pd.DataFrame({k: v['0.3'] for k, v in r75['table1'].items()}, index=['mae', 'sd']).T.round(2).to_csv(f'{TAB}/fig5_recon_table1_rate0.3.csv')

# =================================================================================================================
# FIG 6  (C3) never-observed sensors: level unidentifiable, shape best from road-graph neighbours.  source: 78 v2
# =================================================================================================================
r78 = json.load(open(f'{R}/78_newsensor_summary_h1_c500_dense.json'))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
pts = [('none', 'nograph', 'learned: no graph', C['none']), ('geo', 'clean', 'learned: geometry', C['geo']),
       ('graph', 'clean', 'learned: graph', C['graph']), ('graph_aug', 'clean', 'learned: graph + aug', C['aug'])]
rows = []
for m, g, lbl, col in pts:
    v = r78['models']['recon'][m][g]; a.errorbar(v['MAE_new'][0], v['MAE_new_cal'][0], xerr=v['MAE_new'][1], yerr=v['MAE_new_cal'][1],
                                                  fmt='o', ms=6, color=col, capsize=2, label=lbl, mec='white', mew=1)
    rows.append(dict(method=lbl, raw=v['MAE_new'][0], shape=v['MAE_new_cal'][0], corr=v['corr_new'][0]))
for k, lbl, col in [('nbr_graph', 'road-graph neighbour mean', C['graph_nid']), ('knn_euclid', 'Euclidean kNN mean', C['nid']),
                    ('global_tow', 'network weekly profile', C['ink2'])]:
    v = r78['baselines']['recon'][k]; a.plot(v['MAE_new'], v['MAE_new_cal'], marker='D', ms=6, ls='', color=col, label=lbl, mec='white', mew=1)
    rows.append(dict(method=lbl, raw=v['MAE_new'], shape=v['MAE_new_cal'], corr=v['corr_new']))
a.set_xlabel('raw MAE (level + shape)'); a.set_ylabel('shape-only MAE (per-sensor affine fit)'); a.set_title('(a) current state of never-observed sensors')
a.legend(loc='upper left', bbox_to_anchor=(0, -.2), fontsize=6, ncol=3); a.grid(True, color=C['grid'], lw=.6); a.set_axisbelow(True)
pd.DataFrame(rows).round(3).to_csv(f'{TAB}/fig6_newsensor_recon.csv', index=False)
lbls = ['road-graph\nneighbours', 'Euclidean\nkNN', 'best learned\n(graph+aug)']
v = [r78['baselines']['recon']['nbr_graph']['MAE_new_cal'], r78['baselines']['recon']['knn_euclid']['MAE_new_cal'],
     r78['models']['recon']['graph_aug']['clean']['MAE_new_cal'][0]]
bars(b, lbls, v, [C['graph_nid'], C['nid'], C['aug']], ylim=(0, 130)); b.set_ylabel('shape-only MAE'); b.set_title('(b) who knows the new sensor\'s rhythm?')
save(fig, 'fig6_new_sensor_virtual_sensing')
json.dump(STATUS, open(f'{FIG}/_status.json', 'w'), indent=1); print(STATUS)

# =================================================================================================================
# FIG 7  (C2 theory) direction identifiability vs sampling interval.  source: results/92_dir_resolution.json
# =================================================================================================================
d92 = json.load(open(f'{R}/92_dir_resolution.json'))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=.32)); rows = []
for ds in ['PEMS04', 'PEMS08', 'gomo']:
    ks = sorted([k for k in d92 if k.split('|')[0] == ds], key=lambda k: int(k.split('|')[1])); dts = [int(k.split('|')[1]) for k in ks]
    acc = [d92[k]['dir_acc'] for k in ks]; snr = [d92[k]['edge_score_mean'] / d92[k]['null2hop_score_sd'] for k in ks]
    a.plot(dts, acc, marker='o', ms=4, lw=2, color=DS_C[ds], label=DS_NAME[ds]); b.plot(dts, snr, marker='o', ms=4, lw=2, color=DS_C[ds], label=DS_NAME[ds])
    rows += [dict(ds=ds, dt=t, dir_acc=d92[k]['dir_acc'], edge_score=d92[k]['edge_score_mean'], sigma_null=d92[k]['null2hop_score_sd'],
                  tau_s=d92[k]['tau_s_median'], tau_over_dt=d92[k]['tau_over_dt_median'], auc_all=d92[k]['auc_all'], auc_hard=d92[k]['auc_hard'])
             for k, t in zip(ks, dts)]
for ax in (a, b):
    ax.set_xscale('log'); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([5, 15, 30, 60]); ax.set_xticklabels(['5', '15', '30', '60'])
    ax.set_xlim(4, 75); ax.set_xlabel('sampling interval (min)'); ax.yaxis.grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)
a.axhline(.5, color='#999999', lw=.7, ls='--'); a.set_ylabel('direction accuracy (one-way edges)'); a.set_title('(a) direction from data vs sampling interval')
b.axhline(1, color='#999999', lw=.7, ls='--'); b.text(74, 1.05, 'criterion: signal = confounding floor', ha='right', fontsize=6.3, color=C['ink2'])
b.set_ylabel('E s / σ_null'); b.set_title('(b) edge signal over confounding floor'); a.legend(loc='upper right', fontsize=6.5)
save(fig, 'fig7_direction_vs_resolution'); pd.DataFrame(rows).round(4).to_csv(f'{TAB}/fig7_direction_resolution.csv', index=False)

# =================================================================================================================
# FIG 8  (C1.3b / C4) real matching errors frozen vs retrained; calendar-residual learning.  source: 95, resolution_v2
# =================================================================================================================
e95 = json.load(open(f'{R}/95_real_err_eval.json'))
def rv(ds, g):
    fs = sorted(glob.glob(f'{R}/resolution_v2/{ds}__dt15__{g}__s[0-9].json')); x = [json.load(open(f))['test']['MAE_all'] for f in fs]
    return (float(np.mean(x)), float(np.std(x)), len(x)) if x else (np.nan, np.nan, 0)
errs = [('nearest', 'nearest-edge\nmatch'), ('opp25', 'opposite lane\n25 %'), ('road250', 'adjacent road\n50 %'), ('stale10', 'stale map\n10 %')]
fz = {k: ms([e95[f'gomo__dt15__true__s{s}'][k] for s in range(3)]) for k, _ in errs}
fz_r = {k: ms([e95[f'gomo__dt15__true__s{s}'][f'randmatch_{k}'] for s in range(3)]) for k, _ in errs}
rt = {k: rv('gomo', f'err-{k}') for k, _ in errs}; rt_true, rt_id, rt_nid = rv('gomo', 'true'), rv('gomo', 'identity'), rv('gomo', 'nid')
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.7), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.3)); xs = np.arange(len(errs)); w = .27
for j, (d, lbl, col) in enumerate([(fz, 'frozen (trained on true graph)', C['dcrnn']), (fz_r, 'frozen, size-matched random error', C['data']),
                                    (rt, 'retrained on the erroneous graph', C['graph'])]):
    a.bar(xs + (j - 1) * w, [d[k][0] for k, _ in errs], w * .92, yerr=[d[k][1] for k, _ in errs], color=col, label=lbl, ecolor='#444444', capsize=1.5, error_kw=dict(lw=.6))
a.axhline(rt_true[0], color=C['graph_nid'], lw=.9, ls='--'); a.text(3.45, rt_true[0] + 4, f'true graph {rt_true[0]:.1f}', ha='right', fontsize=6.3, color=C['graph_nid'])
a.set_xticks(xs); a.set_xticklabels([l for _, l in errs], fontsize=6.5); a.set_ylabel('test MAE (GO-MO, 15 min, 3 seeds)')
a.set_title('(a) real matching errors: harmful only when frozen'); a.legend(loc='upper center', bbox_to_anchor=(.5, -.2), fontsize=6.2, ncol=2); a.yaxis.grid(True, color=C['grid'], lw=.6); a.set_axisbelow(True)
rows = [dict(error=k, frozen=fz[k][0], frozen_random=fz_r[k][0], retrained=rt[k][0], retrained_random=rv('gomo', f'err-randmatch_{k}')[0]) for k, _ in errs]
rows.append(dict(error='true', frozen=rt_true[0], retrained=rt_true[0])); pd.DataFrame(rows).round(2).to_csv(f'{TAB}/fig8a_real_errors.csv', index=False)
G8 = [('nid', 'node ID', C['nid']), ('true', 'road graph', C['graph']), ('true_nid', 'graph + ID', C['graph_nid'])]
rows = []; xs = np.arange(3); w = .2
for j, (g, lbl, col) in enumerate(G8):
    rel = []
    for ds in ['gomo', 'PEMS04', 'PEMS08']:
        ref = rv(ds, 'identity_resid')[0]; m, s, _ = rv(ds, g + '_resid'); rel.append(100 * (m - ref) / ref)
        rows.append(dict(ds=ds, graph=g, plain=rv(ds, g)[0], resid=m, resid_sd=s))
    b.bar(xs + (j - 1) * w, rel, w * .92, color=col, label=lbl)
b.axhline(0, color='#999999', lw=.7); b.set_xticks(xs); b.set_xticklabels(['GO-MO', 'PEMS04', 'PEMS08'])
b.set_ylabel('MAE change vs no-graph residual model (%)'); b.set_title('(b) calendar-residual DCRNN: graph −2 % … +4 %'); b.legend(ncol=3, fontsize=6.2, loc='upper center', bbox_to_anchor=(.5, -.2))
b.yaxis.grid(True, color=C['grid'], lw=.6); b.set_axisbelow(True)
save(fig, 'fig8_real_errors_and_residual'); pd.DataFrame(rows).round(2).to_csv(f'{TAB}/fig8b_residual.csv', index=False)
# =================================================================================================================
# FIG 9  model comparison (complete input, 15 min): STID, DCRNN, Sundial+Transformer, ours. source: zoo, resolution_v2, cpiri_graph, dual
# =================================================================================================================
def zv(ds, g):
    fs = sorted(glob.glob(f'{R}/zoo/{ds}__dt15__stid__{g}__s[0-9].json')); x = [json.load(open(f))['test']['MAE_all'] for f in fs]
    return (float(np.mean(x)), float(np.std(x)), len(x)) if x else (np.nan, np.nan, 0)
def sv(g):  # Sundial + Transformer (72), GO-MO only
    fs = sorted(glob.glob(f'{R}/cpiri_graph/h1_c500_dense__{g}__rep__s[0-9].json')); x = [json.load(open(f))['test_true']['MAE_all'] for f in fs]
    return (float(np.mean(x)), float(np.std(x)), len(x)) if x else (np.nan, np.nan, 0)
DOWN9 = ['down<1h', 'down1-24h', 'down>=1d']
def dv(ds, cfg, what='S0'):  # results/dual (108): complete input (S0) or real outages pooled over down sensors
    tag = ('h1_c500_dense' if ds == 'gomo' else f'{ds}_dt15') + '__' + cfg; x = []
    for f in sorted(glob.glob(f'{R}/dual/{tag}__s[0-9].json')):
        r = json.load(open(f))['res']
        if what == 'S0': x.append(r['S0']['all'])
        else: x.append(sum(r['S2'][s] * r['S2'][f'n|{s}'] for s in DOWN9) / sum(r['S2'][f'n|{s}'] for s in DOWN9))
    return (float(np.mean(x)), float(np.std(x)), len(x)) if x else (np.nan, np.nan, 0)
NAN = (np.nan, np.nan, 0)
OURS = lambda ds: 'tf_gate_true_nid' if ds == 'gomo' else 'stid_gate_true_nid'
TFC = ['tf_self', 'tf_self_nid', 'tf_gate_true', 'tf_gate_true_nid']; STC = ['stid_self', 'stid_self_nid', 'stid_gate_true', 'stid_gate_true_nid']
ROWS9 = ['No graph, no ID', 'Node ID', 'Road graph', 'Graph + ID']


def panel9(series, name, note, dss=('gomo', 'PEMS04', 'PEMS08')):
    fig, axs = plt.subplots(1, len(dss), figsize=(2.55 * len(dss), 2.5), gridspec_kw=dict(wspace=.12)); rows = []
    for ax, ds in zip(axs, dss):
        ys = np.arange(4)[::-1]
        for k, (lbl, f, col, mk) in enumerate(series):
            vals = [f(ds, i) for i in range(4)]
            ax.errorbar([v[0] for v in vals], ys + (1.5 - k) * .17, xerr=[v[1] for v in vals], fmt=mk, ms=10 if mk == '*' else 4.8, color=col,
                        ecolor=col, elinewidth=.7, capsize=1.5, mec='white', mew=.6, label=lbl, lw=0)
            for nm, v in zip(ROWS9, vals):
                if v[2]: rows.append(dict(ds=ds, setting=nm, model=lbl, mae=v[0], sd=v[1], n=v[2]))
        ax.set_yticks(ys); ax.set_yticklabels(ROWS9 if ds == dss[0] else []); ax.set_ylim(-.6, 3.6)
        ax.set_title(DS_NAME[ds].split(' (')[0]); ax.set_xlabel('MAE'); ax.xaxis.grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, -.04), ncol=len(series), fontsize=6.5)
    save(fig, name); pd.DataFrame(rows).round(3).to_csv(f'{TAB}/{name}.csv', index=False)


# (a) complete input: STID / DCRNN clean-trained (zoo, resolution_v2); Sundial+Transformer = 72 on GO-MO, 108 tf on PEMS; ours = 108 S0
SET9 = [('none', 'identity', 'none'), ('nid', 'nid', 'none_nid'), ('true', 'true', 'bias'), ('true_nid', 'true_nid', 'bias_nid')]
panel9([('STID', lambda ds, i: zv(ds, SET9[i][0]), C['nid'], 'o'), ('DCRNN', lambda ds, i: rv(ds, SET9[i][1]), C['graph'], 's'),
        ('Sundial + Transformer', lambda ds, i: sv(SET9[i][2]) if ds == 'gomo' else dv(ds, TFC[i]), C['aug'], 'D'),
        ('Ours (gated)', lambda ds, i: dv(ds, OURS(ds)) if i == 3 else NAN, C['graph_nid'], '*')], 'fig9_stid_residual', 'complete')
# (b) real outages, down sensors only: all models outage-trained (108); graph enters through the gate
panel9([('STID', lambda ds, i: dv(ds, STC[i], 'down'), C['nid'], 'o'),
        ('DCRNN', lambda ds, i: dv(ds, 'dcrnn_self', 'down') if (i == 2 and ds == 'gomo') else NAN, C['graph'], 's'),
        ('Sundial + Transformer', lambda ds, i: dv(ds, TFC[i], 'down'), C['aug'], 'D')], 'fig9b_outage_models', 'down')
panel9([('STID', lambda ds, i: dv(ds, STC[i], 'down'), C['nid'], 'o'),
        ('Sundial + Transformer', lambda ds, i: dv(ds, TFC[i], 'down'), C['aug'], 'D')], 'fig9c_outage_pems', 'down', ('PEMS04', 'PEMS08'))
STATUS['fig9'] = 'complete'
STATUS['fig4'] = 'GO-MO 15-min; PEMS/GO-MO multi-resolution in fig7'; STATUS['fig7'] = 'complete'; STATUS['fig8'] = 'complete'
json.dump(STATUS, open(f'{FIG}/_status.json', 'w'), indent=1); print(STATUS)
