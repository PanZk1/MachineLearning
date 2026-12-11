"""Paper figures for the five headline conclusions of the missing-input study (English, concise labels).
  fig17_ablation      : own-history vs neighbours vs flat vs gated, by sensor state, road vs straight-line gated    <- results/111_dual_summary.json
  fig18_baselines     : published models, clean-trained vs outage-trained, vs ours                   <- results/dual/*.json
  fig19_duration      : error reduction and gate weight vs outage length, two backbones             <- results/dual/*.json
  fig20_density_flow  : sparsification, flow tier, road class                                        <- 112 json + dual per-node npz
  fig21_datasets      : sampling interval and dataset; real vs shuffled graph; graph beyond node ID  <- 113 json, 111 json, results/zoo
Run: .venv/bin/python thesis_package/code/make_figures_v5.py"""
import glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/home/pzhou27/project/ML_task'; FIG = f'{P}/thesis_package/figures'; R = f'{P}/results'
C = dict(ours='#00b894', self='#257de0', nbr='#f2a600', flat='#6a4ce2', prof='#9a9a9a', dcrnn='#ec4647', cpiri='#6a4ce2',
         stid='#f47230', euclid='#f2a600', shuf='#ec4647', ink='#191919', ink2='#666666', grid='#e9e9e9')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
                     'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.8, 'axes.edgecolor': '#888888',
                     'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.major.width': .6,
                     'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.dpi': 300, 'legend.frameon': False, 'lines.linewidth': 1.4})
ST = ['clean12', 'down<1h', 'down1-24h', 'down>=1d']; STL = ['Complete', '<1 h', '1–24 h', '≥1 d']; DOWN = ST[1:]


def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(f'{FIG}/{name}.{ext}')
    plt.close(fig); print('wrote', name)


def style(ax, ygrid=True):
    (ax.yaxis if ygrid else ax.xaxis).grid(True, color=C['grid'], lw=.6); ax.set_axisbelow(True)


def letter(ax, s, x=-.16):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def dual(tag, ds='h1_c500_dense'):
    """mean and sd over seeds of S2 strata + S0 for one results/dual config"""
    fs = sorted(glob.glob(f'{R}/dual/{ds}__{tag}__s[0-9].json')); rs = [json.load(open(f))['res'] for f in fs]
    out = {}
    for k in ST + ['S0']:
        v = [r['S0']['all'] if k in ('S0', 'clean12') else r['S2'][k] for r in rs]; out[k] = (float(np.mean(v)), float(np.std(v)))
    return out


T = json.load(open(f'{R}/111_dual_summary.json'))['table']
t = lambda k, s: (T[k]['S0|all' if s == 'clean12' else f'S2|{s}']['mean'], T[k]['S0|all' if s == 'clean12' else f'S2|{s}'].get('sd', 0))
x = np.arange(len(ST))

# ===================================== fig17: ablation of our own model =====================================
fig, a = plt.subplots(figsize=(4.0, 2.6))
M = [('tf_self', 'Own history', C['self'], 'o', '-'), ('graph_true', 'Road neighbours', C['nbr'], 's', '-'), ('tf_flat_true', 'Flat fusion', C['flat'], 'D', '-'),
     ('tf_gate_euclid', 'Gated, straight-line', '#8c96a8', '^', ':'), ('tf_gate_true', 'Gated, road', C['ours'], 'o', '-')]
a.plot(x, [t('profile', s)[0] for s in ST], ls='--', color=C['prof'], lw=1, label='Calendar')
for k, nm, col, mk, ls in M:
    v = [t(k, s) for s in ST]
    a.errorbar(x, [m for m, _ in v], yerr=[e for _, e in v], color=col, marker=mk, ls=ls, ms=4.5, mec='white', mew=.7, capsize=1.5,
               elinewidth=.6, lw=2.2 if k == 'tf_gate_true' else 1.3, label=nm, zorder=3 if k == 'tf_gate_true' else 2)
for xx, s_ in zip(x, ST): a.text(xx, t('tf_gate_true', s_)[0] - 1.6, f"{t('tf_gate_true', s_)[0]:.1f}", ha='center', va='top', fontsize=6, color=C['ink2'])
a.set_ylim(43, 83); a.set_xticks(x); a.set_xticklabels(STL); a.set_xlabel('Sensor state'); a.set_ylabel('MAE, veh/h'); style(a)
a.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.2), columnspacing=1.0, handlelength=1.8)
save(fig, 'fig17_ablation')

# ===================================== fig18: vs published models =====================================
B = [('dcrnn', 'DCRNN', C['dcrnn'], 's'), ('cpiri', 'CPiRi', C['cpiri'], '^'), ('stid', 'STID', C['stid'], 'D')]
tags = {'dcrnn': ('dcrnn_self_clean', 'dcrnn_self'), 'cpiri': ('cpiri_self_clean', 'cpiri_self'), 'stid': ('stid_self_clean_nid', 'stid_self_nid')}
ours = dual('tf_gate_true_nid'); stidg = dual('stid_gate_true_nid'); prof = [t('profile', s)[0] for s in ST]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=False, gridspec_kw=dict(wspace=.28)); rows = []
for i, ax in enumerate(axs):
    ax.plot(x, prof, ls='--', color=C['prof'], lw=1, label='Calendar')
    for k, nm, col, mk in B:
        d = dual(tags[k][i]); CAP = 81 if i == 1 else 1e9
        for xx, s_ in zip(x, ST):
            if d[s_][0] > CAP: ax.text(xx, CAP + 1.3, f'{d[s_][0]:.0f}', ha='center', va='bottom', fontsize=6, color=col)
        ax.errorbar(x, [min(d[s][0], CAP + .6) for s in ST], yerr=[0 if d[s][0] > CAP else d[s][1] for s in ST], color=col, marker=mk, ms=4.2,
                                          mec='white', mew=.7, capsize=1.3, elinewidth=.6, label=nm)
        rows += [dict(train='clean' if i == 0 else 'outage', model=nm, state=s, mae=d[s][0], sd=d[s][1]) for s in ST]
    if i == 1:
        ax.errorbar(x, [stidg[s][0] for s in ST], yerr=[stidg[s][1] for s in ST], color=C['stid'], marker='D', mfc='white', ms=4.2,
                    ls=':', capsize=1.3, elinewidth=.6, label='STID + gate')
    ax.errorbar(x, [ours[s][0] for s in ST], yerr=[ours[s][1] for s in ST], color=C['ours'], marker='o', ms=4.8, mec='white', mew=.7,
                lw=2.2, capsize=1.3, elinewidth=.6, label='Ours', zorder=4)
    for xx, s_ in zip(x, ST): ax.text(xx, ours[s_][0] * (.93 if i == 0 else 1) - (0 if i == 0 else 1.2), f'{ours[s_][0]:.1f}', ha='center', va='top', fontsize=6, color=C['ink2'])
    ax.set_xticks(x); ax.set_xticklabels(STL); ax.set_xlabel('Sensor state'); style(ax)
    ax.set_title(['Baselines trained on complete data', 'Baselines trained with outages'][i])
axs[0].set_yscale('log'); axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); axs[0].set_yticks([50, 100, 200, 400]); axs[0].set_yticklabels(['50', '100', '200', '400']); axs[0].set_ylim(40, 420)
axs[0].set_ylabel('MAE, veh/h'); axs[1].set_ylim(42, 86); letter(axs[0], 'a', -.15); letter(axs[1], 'b', -.12)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, ncol=6, loc='upper center', bbox_to_anchor=(.5, 1.07), columnspacing=1.1)
save(fig, 'fig18_baselines'); rows += [dict(train='-', model='Ours', state=s, mae=ours[s][0], sd=ours[s][1]) for s in ST]
pd.DataFrame(rows).round(2).to_csv(f'{FIG}/fig18_baselines.csv', index=False)

# ===================================== fig19: outage duration =====================================
BK = [('Sundial backbone', 'tf_self_nid', 'tf_gate_true_nid', C['ours']), ('STID backbone', 'stid_self_nid', 'stid_gate_true_nid', C['stid'])]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=.3)); w = .36
for j, (nm, ks, kg, col) in enumerate(BK):
    s_, g_ = dual(ks), dual(kg); red = [100 * (s_[s][0] - g_[s][0]) / s_[s][0] for s in ST]
    bars = a.bar(x + (j - .5) * w, red, w * .9, color=col, label=nm)
    for xx, r, s__ in zip(x + (j - .5) * w, red, ST):
        a.text(xx, max(r, 0) + .8, f'{r:.0f}%\n{s_[s__][0]:.0f}\n→{g_[s__][0]:.0f}'.replace('-0%', '0%'), ha='center', va='bottom', fontsize=5.4, color=C['ink2'], linespacing=1.05)
a.axhline(0, color='#888888', lw=.6); a.set_xticks(x); a.set_xticklabels(STL); a.set_xlabel('Sensor state'); a.set_ylabel('Error reduction vs own history, %')
a.set_ylim(-4, 52); style(a); letter(a, 'a', -.13); a.legend(loc='upper left')
gw = {'Sundial backbone': T['tf_gate_true']['gate'], 'STID backbone': T['stid_gate_true']['gate']}
for nm, _, _, col in BK: b.plot(x, [gw[nm][s] for s in ST], marker='o', ms=4.5, mec='white', mew=.7, color=col, label=nm)
b.set_ylim(0, 1); b.set_xticks(x); b.set_xticklabels(STL); b.set_xlabel('Sensor state'); b.set_ylabel('Gate weight on neighbours')
style(b); letter(b, 'b', -.13); b.legend(loc='lower right')
save(fig, 'fig19_duration')

# ===================================== fig20: density, flow, road class =====================================
D = json.load(open(f'{R}/112_density_strata.json'))['density']; qs = sorted(D['gate'], key=float)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=.42))
for k, nm, col, mk in [('self', 'Own history', C['self'], 'o'), ('euclid', 'Gated, straight-line kNN', C['euclid'], 's'), ('gate', 'Gated, road graph', C['ours'], 'o')]:
    a.plot([100 * float(q) for q in qs], [D[k][q]['down'] for q in qs], marker=mk, ms=4.2, mec='white', mew=.7, color=col, label=nm,
           lw=2.2 if k == 'gate' else 1.3)
a.set_xticks([0, 25, 50, 75]); a.set_xlabel('Extra sensors removed, %'); a.set_ylabel('MAE on down sensors, veh/h'); style(a); letter(a, 'a', -.2)
a.legend(loc='upper left', fontsize=6.3)
# per-sensor pooled errors on down windows, 3 test-donor seeds
g = np.load(f'{P}/data/gomo/slice_h1_c500_dense/graph.npz'); ids = g['ids']


def pernode(cfg):
    s = n = 0
    for sd in range(3):
        z = np.load(f'{R}/dual/h1_c500_dense__{cfg}__s{sd}__pernode.npz')
        for k in DOWN: s = s + z[f'{k}|sum']; n = n + z[f'{k}|n']
    return s, n


eg, n = pernode('tf_gate_true_nid'); es, _ = pernode('tf_self_nid'); ok = n >= 36
V = np.load(f'{P}/data/gomo/slice_h1_c500_dense/flow.npy'); TR = int(.7 * len(V)); Vt = V[:TR]
flow = np.where(Vt > 0, Vt, np.nan); flow = np.nanmean(flow, 0)
rc = pd.read_csv(f'{P}/data/gomo/sensor_to_rng.csv').set_index('sensor_id').reindex(ids)['highway'].astype(str).values
hwy = np.isin(rc, ['motorway', 'motorway_link', 'trunk', 'trunk_link']); rng = np.random.default_rng(0)


def red(m):  # pooled error reduction on the sensors in m, node bootstrap 95% CI
    idx = np.where(m & ok)[0]; f = lambda i: 100 * (1 - eg[i].sum() / es[i].sum())
    bs = [f(idx[rng.integers(0, len(idx), len(idx))]) for _ in range(2000)]
    return f(idx), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(idx), es[idx].sum() / n[idx].sum(), eg[idx].sum() / n[idx].sum()


qf = np.nanquantile(flow[ok], [1 / 3, 2 / 3]); tiers = [flow < qf[0], (flow >= qf[0]) & (flow < qf[1]), flow >= qf[1]]
rows = []
for ax, groups, labels, ttl, L in [(b, tiers, ['Low', 'Mid', 'High'], 'Mean flow tercile', 'b'), (c, [~hwy, hwy], ['Urban', 'Highway'], 'Road class', 'c')]:
    labels = list(labels)
    for i, (m, lb) in enumerate(zip(groups, labels)):
        r, lo, hi, nn, ms, mg = red(m); ax.bar(i, r, .62, color=C['ours']); ax.errorbar(i, r, yerr=[[r - lo], [hi - r]], fmt='none', ecolor='#444444', capsize=2, lw=.7)
        ax.text(i, hi + .8, f'{ms:.0f}→{mg:.0f}', ha='center', va='bottom', fontsize=6, color=C['ink2'])
        labels[i] = f'{lb}\nn={nn}'; rows.append(dict(group=ttl, level=lb, reduction=r, lo=lo, hi=hi, n=nn, mae_own=ms, mae_gated=mg))
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels); ax.set_xlabel(ttl); ax.set_ylabel('Error reduction, %'); ax.set_ylim(0, 33); style(ax); letter(ax, L, -.3)
save(fig, 'fig20_density_flow'); pd.DataFrame(rows).round(2).to_csv(f'{FIG}/fig20_flow_roadclass.csv', index=False)

# ===================================== fig21: datasets and sampling interval =====================================
PM = json.load(open(f'{R}/113_pems_summary.json'))


def pooled(tab, cnt, k): return sum(tab[k][f'S2|{s}'] * cnt[f'S2|{s}'] for s in DOWN) / sum(cnt[f'S2|{s}'] for s in DOWN)


def lab(ax, i, r, m0, m1, pad, fmt, sep=''):  # percent change, then MAE baseline -> ours
    ax.text(i, max(r, 0) + pad, f'{r:{fmt}}%\n{m0:.1f}{sep}→{m1:.1f}', ha='center', va='bottom', fontsize=5.3, color=C['ink2'], linespacing=1.1)


DS = [('h1_c500_dense', 'GO-MO\n15 min'), ('PEMS04_dt5', 'PEMS04\n5 min'), ('PEMS04_dt15', 'PEMS04\n15 min'), ('PEMS08_dt5', 'PEMS08\n5 min'), ('PEMS08_dt15', 'PEMS08\n15 min')]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.6, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1.1, 1.3], wspace=.42)); rows = []
xs = np.arange(len(DS))
for i, (k, lb) in enumerate(DS):
    tb, cn = PM[k]['table'], PM[k]['counts']; m0, m1 = pooled(tb, cn, 'stid_self'), pooled(tb, cn, 'stid_gate'); r = 100 * (1 - m1 / m0)
    a.bar(i, r, .62, color=C['ours'] if r > 0 else C['prof']); lab(a, i, r, m0, m1, 1, '.0f')
    rows.append(dict(panel='a', ds=k, value=r, mae_base=m0, mae_ours=m1))
a.set_ylim(-4, 25); a.axhline(0, color='#888888', lw=.6); a.set_xticks(xs); a.set_xticklabels([l for _, l in DS], fontsize=6); a.set_ylabel('Error reduction on down sensors, %')
style(a); letter(a, 'a', -.18)
# real vs shuffled graph inside the gate, pooled over down sensors
SH = [('GO-MO*', None), ('PEMS04', 'PEMS04_dt15'), ('PEMS08', 'PEMS08_dt15')]
cnt_g = PM['h1_c500_dense']['counts']
for i, (lb, k) in enumerate(SH):
    if k is None: real = sum(t('tf_gate_true', s)[0] * cnt_g[f'S2|{s}'] for s in DOWN) / sum(cnt_g[f'S2|{s}'] for s in DOWN); sh = sum(t('tf_gate_shuffle', s)[0] * cnt_g[f'S2|{s}'] for s in DOWN) / sum(cnt_g[f'S2|{s}'] for s in DOWN)
    else: real = pooled(PM[k]['table'], PM[k]['counts'], 'stid_gate'); sh = pooled(PM[k]['table'], PM[k]['counts'], 'stid_gate_shuffle')
    r = 100 * (sh - real) / sh; b.bar(i, r, .62, color=C['ours'] if r > 0 else C['prof'])
    lab(b, i, r, sh, real, .2, '.1f'); rows.append(dict(panel='b', ds=lb, value=r, mae_base=sh, mae_ours=real))
b.axhline(0, color='#888888', lw=.6); b.set_xticks(range(3)); b.set_xticklabels([l for l, _ in SH]); b.set_ylabel('Gain of real over shuffled graph, %')
b.set_ylim(-2, 9); style(b); letter(b, 'b', -.24)


def zoo(ds, g):
    v = [json.load(open(f))['test']['MAE_all'] for f in sorted(glob.glob(f'{R}/zoo/{ds}__dt15__stid__{g}__s[0-9].json'))]
    return float(np.mean(v))


ZD = [('gomo_h1_urb', 'GO-MO\nurban'), ('gomo_h1_hwy_q06', 'GO-MO\nhighway'), ('PEMS04', 'PEMS04\n'), ('PEMS08', 'PEMS08\n')]
for i, (k, lb) in enumerate(ZD):
    m0, m1 = zoo(k, 'nid'), zoo(k, 'true_nid'); r = 100 * (m0 - m1) / m0; c.bar(i, r, .62, color=C['ours'] if r > 0 else C['prof'])
    lab(c, i, r, m0, m1, .05, '.1f', '\n'); rows.append(dict(panel='c', ds=k, value=r, mae_base=m0, mae_ours=m1))
c.axhline(0, color='#888888', lw=.6); c.set_xticks(range(4)); c.set_xticklabels([l for _, l in ZD], fontsize=6); c.set_ylabel('Gain of graph over node ID, %')
c.set_ylim(-1, 1.6); style(c); letter(c, 'c', -.24)
save(fig, 'fig21_datasets'); pd.DataFrame(rows).round(3).to_csv(f'{FIG}/fig21_datasets.csv', index=False)

# ===================================== fig22: main comparison table as a figure =====================================
import os
SHOW_HA = int(os.environ.get('SHOW_HA', 1))
PANELS = [('Trained on complete data', [('DCRNN', 'dcrnn_self_clean', C['dcrnn']), ('CPiRi', 'cpiri_self_clean', C['cpiri']),
                                        ('STID', 'stid_self_clean_nid', C['stid'])], None),
          ('Trained on data with outages', [('DCRNN', 'dcrnn_self', C['dcrnn']), ('CPiRi', 'cpiri_self', C['cpiri']), ('STID', 'stid_self_nid', C['stid']),
                                            ('Sundial, own path', 'tf_self_nid', C['self']), ('STID + gate', 'stid_gate_true_nid', '#f6a77c'),
                                            ('Ours', 'tf_gate_true_nid', C['ours'])], 86)]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[.85, 1.35], wspace=.18)); rows = []
for ax, (ttl, mods, cap), L in zip(axs, PANELS, 'ab'):
    mods = ([('Historical average', None, C['prof'])] if SHOW_HA else []) + mods
    nb = len(mods); w = .86 / nb
    for j, (nm, tag, col) in enumerate(mods):
        v = [(t('profile', s_)[0], 0) for s_ in ST] if tag is None else [dual(tag)[s_] for s_ in ST]
        xs_ = x + (j - (nb - 1) / 2) * w; top = [min(m, cap) if cap else m for m, _ in v]
        ax.bar(xs_, top, w * .9, color=col, label=nm, zorder=2)
        for xx, (m, e), tp in zip(xs_, v, top):
            clipped = cap is not None and m > cap
            ax.text(xx, tp * (1.04 if cap is None else 1) + (0 if cap is None else .6), f'{m:.0f}' if m >= 100 else f'{m:.1f}', rotation=90,
                    ha='center', va='bottom', fontsize=5.2, color=col if clipped else C['ink2'], fontweight='bold' if clipped else 'normal')
            if clipped: ax.plot([xx - w * .45, xx + w * .45], [cap - 1.2, cap - .4], color='white', lw=1.6, zorder=3)
        rows += [dict(panel=ttl, model=nm, state=s_, mae=m, sd=e) for s_, (m, e) in zip(ST, v)]
    ax.set_xticks(x); ax.set_xticklabels(STL); ax.set_xlabel('Sensor state'); style(ax); ax.set_title(ttl); letter(ax, L, -.16 if L == 'a' else -.1)
    ax.legend(ncol=2 if L == 'a' else 3, loc='upper center', bbox_to_anchor=(.5, -.24), columnspacing=1, handlelength=1.2)
axs[0].set_yscale('log'); axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); axs[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axs[0].set_yticks([50, 100, 200, 400]); axs[0].set_yticklabels(['50', '100', '200', '400']); axs[0].set_ylim(40, 650); axs[0].set_ylabel('MAE, veh/h')
axs[1].set_ylim(40, 96)
save(fig, 'fig22_main_comparison' + ('' if SHOW_HA else '_noHA')); pd.DataFrame(rows).round(2).to_csv(f'{FIG}/fig22_main_comparison.csv', index=False)
