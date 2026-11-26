"""fig6: downstream gap recovered @60 min (frozen DCRNN, test), p=20%: oracle-budget repair by method + WaveAudit threshold."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = pd.read_csv('results/18_repair_downstream_ref_s0.csv'); T = pd.read_csv('results/20_repair_threshold_ref_s0.csv')
TE = pd.read_csv('results/20_repair_threshold_ref_s0_ext.csv')
T = pd.concat([T[(T.split == 'test') & (T['mode'] == 'add') & (T.t == 0.05)], TE[(TE.split == 'test') & (TE.t == 0.8)]])
groups = [('delete', 'random', 'Missing edges'), ('add', 'dist_matched', 'Spurious, distance-matched'), ('add', 'random', 'Spurious, random')]
methods = [('random', 'Random', '#b8bcc4'), ('CPiRi-attn (proposal)', 'CPiRi attention (proposal)', '#eb6834'),
           ('Pearson', 'Pearson', '#7d8590'), ('WaveAudit', 'WaveAudit, budget k', '#9fc2ee'), ('thr', 'WaveAudit, threshold (no oracle)', '#2a78d6')]
fig, ax = plt.subplots(figsize=(10, 4.6)); w = 0.16; x = np.arange(len(groups))
for j, (m, lab, c) in enumerate(methods):
    v = []
    for mode, smp, _ in groups:
        src = T if m == 'thr' else R[R.method == m]
        v.append(100 * src[(src['mode'] == mode) & (src.sampling == smp) & (src.p == 0.2)]['gap_MAE@60'].mean())
    b = ax.bar(x + (j - 2) * w, v, w * 0.92, color=c, label=lab)
    for xi, vi in zip(x + (j - 2) * w, v):
        ax.text(xi, vi + (3 if vi >= 0 else -3), f'{vi:.0f}', ha='center', va='bottom' if vi >= 0 else 'top', fontsize=8, color='#33373d')
ax.axhline(0, color='#33373d', lw=0.8); ax.set_xticks(x, [g[2] for g in groups]); ax.set_ylim(-135, 110)
ax.set_ylabel('Gap recovered at 60 min (%)'); ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#e4e6ea', lw=0.6); ax.set_axisbelow(True)
ax.set_title('Repairing a 20%-corrupted graph: only WaveAudit helps the frozen DCRNN', loc='left', fontsize=12)
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc='upper left')
fig.text(0.01, 0.01, 'Gap recovered = (MAE_corrupt − MAE_repair)/(MAE_corrupt − MAE_clean); 0 = no repair, 100 = clean graph. Test, 3 corruption seeds.', fontsize=7.5, color='#5a6474')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig('figures/fig6_downstream_repair.png', dpi=200)
