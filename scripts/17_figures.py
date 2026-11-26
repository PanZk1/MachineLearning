"""Figures for slides / paper. All numbers are read from results/*.csv and data/*.npy produced by scripts 01-16."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, 'scripts'); from common import *

# reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#a3a29c', '#e6e5e0', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
                     'font.size': 13, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                     'axes.titlesize': 15, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlelocation': 'left'})
OUT = 'figures'
import os; os.makedirs(OUT, exist_ok=True)
A, V, D, E = load(); edge = (A > 0) & OFF


# ---------------- Fig 1: a real congestion event on a one-way link
def events(X, thr_on=45, thr_off=55):
    below = X < thr_on
    prev_above = pd.DataFrame(~below).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
    prev_below = pd.DataFrame(below).rolling(6, min_periods=6).sum().shift(1).fillna(0).values == 6
    return below & prev_above, (X >= thr_off) & prev_below

X = np.where(V[:TR] == 0, np.nan, V[:TR]).astype(float); Xf = np.nan_to_num(X, nan=65.0)
# illustration only: sustained events (30 min below 45 before an onset is not required; 30 min above 55 after a recovery)
Xs = pd.DataFrame(Xf)
on = (Xf < 45) & (Xs.rolling(6).min().shift(1).values >= 45) & (Xs[::-1].rolling(6).max()[::-1].values < 45)
rec = (Xf >= 55) & (Xs.rolling(12).max().shift(1).values < 45) & (Xs[::-1].rolling(6).min()[::-1].values >= 55)
ow = np.argwhere(edge & ~edge.T)
best = None
for i, j in ow:  # i upstream -> j downstream
    for t in np.where(on[:, j])[0]:
        ti = np.where(on[t + 1:t + 13, i])[0]
        if len(ti) == 0: continue
        ti = t + 1 + ti[0]
        ri = np.where(rec[ti:ti + 48, i])[0]; rj = np.where(rec[t:t + 48, j])[0]
        if len(ri) == 0 or len(rj) == 0: continue
        ri, rj = ti + ri[0], t + rj[0]
        if not (3 <= rj - ri <= 18 and 2 <= ti - t <= 10): continue
        seg = X[t - 24:rj + 24][:, [i, j]]
        if np.isnan(seg).any(): continue
        rough = np.abs(np.diff(seg, axis=0)).mean()  # prefer smooth, readable traces
        depth = 65 - max(np.nanmin(X[t:rj, i]), np.nanmin(X[t:rj, j]))
        sc = depth - 4 * rough
        if best is None or sc > best[0]: best = (sc, i, j, t, ti, ri, rj)
_, i, j, t, ti, ri, rj = best
s0, s1 = t - 24, rj + 24
full = pd.date_range('2012-03-01', periods=T, freq='5min'); tt = full[s0:s1]
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(tt, X[s0:s1, i], color=BLUE, lw=2, label='Upstream sensor i')
ax.plot(tt, X[s0:s1, j], color=ORANGE, lw=2, label='Downstream sensor j')
ax.set_ylim(0, 92)
for k, c, txt, yy in [(t, ORANGE, '① j congests', 86), (ti, BLUE, '② then i', 79), (ri, BLUE, '③ i recovers', 86), (rj, ORANGE, '④ then j', 79)]:
    ax.axvline(full[k], color=c, lw=1.2, ls=(0, (3, 3)))
    ax.annotate(txt, (full[k], yy), xytext=(5, 0), textcoords='offset points', color=INK, fontsize=12, va='center')
ax.set_ylabel('Speed (mph)')
ax.set_title(f'A real congestion event on a one-way link ({D[i, j]/1000:.1f} km by road), {tt[0]:%a %b %d}')
ax.legend(loc='upper left', frameon=False, ncol=1)
import matplotlib.dates as mdates; ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
fig.text(0.01, 0.01, f'Onset lag {(ti - t) * 5} min, recovery lag {(rj - ri) * 5} min. Shock waves move upstream; dissipation moves downstream.',
         color=INK2, fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f'{OUT}/fig1_wave_event.png', dpi=200); plt.close(fig)
print('fig1 edge', i, j, 'onset lag', ti - t, 'recovery lag', rj - ri)

# ---------------- Fig 2: direction accuracy on 1,111 one-way edges (values from scripts/14 + 15 output)
dirs = [('Lagged corr., differenced (lag 1-6)', .441), ('Lagged corr., residual (lag 1-6)', .440),
        ('Lagged corr., differenced (lag 3-12)', .537), ('Congestion-onset order', 1 - .315),
        ('Recovery order', .713), ('Combined wave score W (config used)', .621)]
fig, ax = plt.subplots(figsize=(10, 4.6))
y = np.arange(len(dirs))[::-1]
cols = [MUTED] * 3 + [BLUE] * 3
ax.barh(y, [d[1] * 100 for d in dirs], color=cols, height=.6)
for yy, (n, v) in zip(y, dirs): ax.text(v * 100 + .8, yy, f'{v*100:.1f}%', va='center', color=INK, fontsize=12)
ax.axvline(50, color=INK2, lw=1.2, ls=(0, (4, 3))); ax.text(50.5, y[0] + .45, 'chance', color=INK2, fontsize=11)
ax.set_yticks(y); ax.set_yticklabels([d[0] for d in dirs]); ax.set_xlim(30, 80); ax.grid(axis='y', visible=False)
ax.set_xlabel('Links oriented correctly (%), 1,111 one-way edges, training period')
fig.suptitle('Time order of traffic events reveals edge direction; correlation does not', x=0.01, ha='left', fontsize=15, fontweight='bold', color=INK)
fig.tight_layout(); fig.savefig(f'{OUT}/fig2_direction_accuracy.png', dpi=200); plt.close(fig)

# ---------------- Fig 3: stability penalty vs upper quantile (windowed Pearson, add/random)
C = pd.read_csv('results/12_controls_detection.csv'); Ev = pd.read_csv('results/13_event_detection.csv')
sel = C[(C['mode'] == 'add') & (C.sampling == 'random')]; sev = Ev[(Ev['mode'] == 'add') & (Ev.sampling == 'random')]
order = [('λ = 2', sel, 'winpearson_rank_lam2'), ('λ = 1', sel, 'winpearson_rank_lam1'), ('λ = 0.5', sel, 'winpearson_rank_lam0.5'),
         ('mean', sev, 'winpearson_mean'), ('q 0.75', sev, 'winpearson_q0.75'), ('q 0.9', sev, 'winpearson_q0.9')]
fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(len(order))
for p, c, mk in [(0.05, AQUA, 'o'), (0.1, BLUE, 's'), (0.2, ORANGE, 'D')]:
    vals = [d[(d.method == m) & (d.p == p)].AUPRC.mean() for _, d, m in order]
    ax.plot(x, vals, color=c, lw=2, marker=mk, ms=8, mec=SURF, mew=1.5, label=f'{int(p*100)}% injected')
    ax.text(x[-1] + .12, vals[-1], f'{int(p*100)}%: {vals[-1]:.3f}', va='center', color=INK2, fontsize=11)
ax.set_ylim(0.06, 0.47)
ax.axvspan(-.4, 2.5, color='#f3e6dd', alpha=.6, lw=0); ax.text(-.3, 0.462, 'penalize variance (proposal)', color=INK2, fontsize=12, va='top')
ax.text(2.7, 0.462, 'favor strong windows (ours)', color=INK2, fontsize=12, va='top')
ax.set_xticks(x); ax.set_xticklabels([o[0] for o in order]); ax.set_xlim(-.4, len(order) - .2)
ax.set_xlabel('How windowed correlation is aggregated across 1,972 windows'); ax.set_ylabel('AUPRC (spurious edges)')
ax.set_title('The stability penalty hurts; an upper quantile helps')
ax.legend(frameon=False, loc='lower right', ncol=3)
fig.tight_layout(); fig.savefig(f'{OUT}/fig3_stability_vs_quantile.png', dpi=200); plt.close(fig)

# ---------------- Fig 4: main detection results at p = 10%
B = pd.read_csv('results/03_detection_all_baselines.csv'); At = pd.read_csv('results/07_attn_detection_stride12_s0.csv')
S1 = pd.read_csv('results/16_ssl_audit.csv'); S2 = pd.read_csv('results/16_ssl_auditstruct.csv')
def g(df, mode, samp, meth, p=0.1): return df[(df['mode'] == mode) & (df.sampling == samp) & (df.method == meth) & (df.p == p)].AUPRC.mean()
rows = [('Random', B, 'random', MUTED), ('CPiRi attention (proposal)', At, 'CPiRi stability-aware (proposal)', ORANGE),
        ('Pearson correlation', B, 'pearson_masked', MUTED), ('Time-series features', S1, 'data', '#8fb6e8'),
        ('+ wave direction', S1, 'data+wave', '#5a97df'), ('WaveAudit w/o reverse-edge feat.', S2, 'geo+data+wave+struct_norev', BLUE),
        ('WaveAudit (full)', S1, 'geo+data+wave+struct', '#1d5aa6')]
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, (mode, samp, title) in zip(axes, [('delete', 'random', 'Missing edges (deleted)'), ('add', 'dist_matched', 'Spurious edges (distance-matched)')]):
    vals = [g(df, mode, samp, m) for _, df, m, _ in rows]; y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=[r[3] for r in rows], height=.62)
    for yy, v in zip(y, vals): ax.text(v + .006, yy, f'{v:.3f}', va='center', color=INK, fontsize=12)
    ax.set_title(title); ax.set_xlim(0, max(vals) * 1.22); ax.grid(axis='y', visible=False); ax.set_xlabel('AUPRC at 10% corruption')
axes[0].set_yticks(np.arange(len(rows))[::-1]); axes[0].set_yticklabels([r[0] for r in rows])
fig.suptitle('Error detection on METR-LA (test corruption seeds)', x=0.01, ha='left', fontsize=16, fontweight='bold', color=INK)
fig.tight_layout(); fig.savefig(f'{OUT}/fig4_detection_results.png', dpi=200); plt.close(fig)

# ---------------- Fig 5: does the score separate true edges from non-edges?
At_s = np.load('results/attn_scores_stride12_s0.npz'); Bs = np.load('results/baseline_scores.npz')
non = (A == 0) & OFF
def pct(s):  # percentile of each pair's score among all off-diagonal pairs
    v = s[OFF]; r = np.argsort(np.argsort(v)) / (len(v) - 1); out = np.zeros_like(s, dtype=float); out[OFF] = r; return out
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
bins = np.linspace(0, 1, 21)
for ax, (name, s) in zip(axes, [('CPiRi attention (best layer), ROC-AUC 0.63', At_s['L0_rank_lam0_sym']), ('Pearson correlation, ROC-AUC 0.74', Bs['pearson_masked'])]):
    P = pct(s)
    ax.hist(P[non], bins=bins, density=True, color=MUTED, alpha=.55, label='Non-edges', edgecolor=SURF, linewidth=1)
    ax.hist(P[edge], bins=bins, density=True, histtype='step', color=BLUE, lw=2.2, label='True road edges')
    ax.set_title(name); ax.set_xlabel('Score percentile among all sensor pairs'); ax.grid(axis='x', visible=False)
axes[0].set_ylabel('Density'); axes[0].legend(frameon=False, loc='upper left')
fig.suptitle('Attention separates real road links from non-links far less than plain correlation', x=0.01, ha='left', fontsize=16, fontweight='bold', color=INK)
fig.tight_layout(); fig.savefig(f'{OUT}/fig5_attention_vs_pearson.png', dpi=200); plt.close(fig)
print('saved figures to', OUT)
