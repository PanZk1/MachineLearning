"""Tables as PNG (English only), numbers read live from data + results json.
 table_flow_mae.png : per dataset, test-period flow level next to MAE (and MAE as % of mean flow).
 table_missing.png  : missingness statistics (results/107).
Run: .venv/bin/python thesis_package/code/make_table_pngs.py"""
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/home/pzhou27/project/ML_task'; sys.path.insert(0, f'{P}/scripts'); import stdata
FIG = f'{P}/thesis_package/figures'; R = f'{P}/results'
G = json.load(open(f'{R}/111_dual_summary.json'))['table']; PE = json.load(open(f'{R}/113_pems_summary.json'))
HEAD, ACC, SOFT, INK = '#1f5aa6', '#ffffff', '#f2f5fa', '#191919'


def draw(rows, colw, path, bold_rows=()):
    nr, nc = len(rows), len(rows[0]); rh = .36
    fig = plt.figure(figsize=(sum(colw), rh * (nr + .4))); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.set_xlim(0, sum(colw)); ax.set_ylim(nr * rh, 0); xs = np.cumsum([0] + colw)
    for i, r in enumerate(rows):
        h = rh * (1.6 if i == 0 else 1); y = 0 if i == 0 else rh * (i + .6)
        fc = HEAD if i == 0 else (SOFT if i % 2 == 0 else 'white')
        ax.add_patch(plt.Rectangle((0, y), sum(colw), h, fc=fc, ec='none'))
        ax.plot([0, sum(colw)], [y + h, y + h], color='#cccccc', lw=.5)
        for j, c in enumerate(r):
            ax.text(xs[j] + (.08 if j == 0 else colw[j] / 2), y + h / 2, c, ha='left' if j == 0 else 'center', va='center',
                    fontsize=8.5, color='white' if i == 0 else INK, fontweight='bold' if (i == 0 or i in bold_rows) else 'normal')
    ax.set_ylim(rh * (nr + .6), 0)
    fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=.03, facecolor='white'); plt.close(fig); print('wrote', path)


pct = lambda m, mu: f'{m:.1f} ({100 * m / mu:.0f}%)'
rows = [['Dataset', 'Interval', 'Detectors', 'Unit', 'Mean\nflow', 'Median\nflow',
         'Gated model\ncomplete input', 'Gated model\ndown ≥1 day', 'Own history only\ndown ≥1 day', 'Calendar profile\ndown ≥1 day']]
for ds, dt, key in [('gomo', 15, None), ('PEMS04', 15, 'PEMS04_dt15'), ('PEMS04', 5, 'PEMS04_dt5'),
                    ('PEMS08', 15, 'PEMS08_dt15'), ('PEMS08', 5, 'PEMS08_dt5')]:
    d = stdata.load(ds, dt); x = d.V[d.VA:]; v = x[x > 0]; mu = float(v.mean())
    if key is None:
        g = lambda m, s: G[m][s]['mean']; gate, own, name, unit = 'tf_gate_true', 'tf_self', 'GO-MO Madrid', 'veh/h'
    else:
        g = lambda m, s, t=PE[key]['table']: t[m][s]; gate, own, name, unit = 'stid_gate', 'stid_self', ds, 'veh/5 min'
    rows.append([name, f'{dt} min', str(d.N), unit, f'{mu:.0f}', f'{np.median(v):.0f}', pct(g(gate, 'S0|all'), mu),
                 pct(g(gate, 'S2|down>=1d'), mu), pct(g(own, 'S2|down>=1d'), mu), pct(g('profile', 'S2|down>=1d'), mu)])
draw(rows, [1.25, .7, .75, .8, .6, .6, 1.25, 1.25, 1.35, 1.35], f'{FIG}/table_flow_mae.png')

m = json.load(open(f'{R}/107_missing_stats.json'))
rows = [['Scope', 'Detectors', 'Missing', 'Detectors with\n≥1-day outage', 'Detector-days with\n≥1 h missing',
         'Outages per\ndetector-month', 'Outage length (h)\np50 / p90 / p99']]
for k, nm in [('all', 'All'), ('inservice', 'In service'), ('slice', 'This slice')]:
    x = m[k]; r = x['run_len_h_pct_50_90_99']
    rows.append([nm, str(x['n_sensors']), f"{100 * x['missing_frac']:.1f}%", f"{100 * x['sensors_with_any_outage_ge_1d']:.1f}%",
                 f"{100 * x['sensor_days_with_ge_1h_missing']:.1f}%", f"{x['outages_per_sensor_month']:.1f}", ' / '.join(f'{v:g}' for v in r)])
draw(rows, [1.0, .8, .7, 1.2, 1.4, 1.2, 1.4], f'{FIG}/table_missing.png')

# ---------------- table_datasets.png : the three forecasting datasets ----------------
INFO = {'gomo': ('GO-MO Madrid', 'Madrid, urban + highway', 'veh/h', 'OpenStreetMap, map-matched'),
        'PEMS04': ('PEMS04', 'San Francisco Bay, freeway', 'veh/5 min', 'distance.csv (ASTGCN)'),
        'PEMS08': ('PEMS08', 'San Bernardino, freeway', 'veh/5 min', 'distance.csv (ASTGCN)')}
rows = [['Dataset', 'Region, road type', 'Detectors', 'Directed\nedges', 'Period', 'Days', 'Raw\ninterval', 'Split\ntrain/val/test',
         'Missing', 'Mean / median\nflow', 'Unit', 'Graph source']]
for ds in ['gomo', 'PEMS04', 'PEMS08']:
    V0, W, BASE, SPLIT, S = stdata.load_raw(ds); T0, N = V0.shape; v = V0[V0 > 0]
    st = np.datetime64(stdata.START[ds]); en = st + np.timedelta64(T0 * BASE - 1, 'm')
    sp = f'{SPLIT[0] * 100:.0f}/{(SPLIT[1] - SPLIT[0]) * 100:.0f}/{(1 - SPLIT[1]) * 100:.0f}'
    nm, reg, unit, src = INFO[ds]
    rows.append([nm, reg, str(N), str(int((W > 0).sum())), f'{str(st)[:10]} – {str(en)[:10]}', f'{T0 * BASE / 1440:.0f}', f'{BASE} min', sp,
                 f'{100 * (V0 == 0).mean():.1f}%', f'{v.mean():.0f} / {np.median(v):.0f}', unit, src])
draw(rows, [1.15, 1.85, .75, .7, 1.85, .5, .65, .95, .65, .95, .8, 2.05], f'{FIG}/table_datasets.png')
