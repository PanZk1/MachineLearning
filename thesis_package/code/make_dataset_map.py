"""Paper figure: the GO-MO Madrid dataset -- standard road network (OSM arterial roads) and detector layout.
(a) city scale: OSM road network by class, all GO-MO detectors coloured by their H1-2024 status, study area outlined
(b) study area h1_c500_dense: arterial roads, the 500 selected detectors (colour = mean flow) and the 1,595 directed
    first-hit edges of the sensor graph
(c) graph statistics: road length of the sensor-graph edges, nearest-neighbour road distance, number of road neighbours
Outputs (thesis_package/explainer/): fig_dataset_map.{pdf,png} (all panels) + fig_dataset_map_{city,area}.{pdf,png}
Usage: PYTHONPATH=scripts .venv/bin/python thesis_package/code/make_dataset_map.py"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/pzhou27/project/ML_task/scripts')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from gomo_common import load_rng, load_sensors, P
OUT = f'{P}/thesis_package/explainer'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8.5, 'axes.linewidth': .6,
                     'pdf.fonttype': 42, 'savefig.dpi': 300})
INK, MUTED = '#1f1f1f', '#6b6b6b'

# ---------------- data
R, E, geom = load_rng(); S = load_sensors()
g = np.load(f'{P}/data/gomo/slice_h1_c500_dense/graph.npz', allow_pickle=True); A = g['A'].astype(bool); D = g['D']; xy = g['xy']; ids = g['ids']
Q = np.load(f'{P}/results/30_quality_2024.npz'); good = Q['good'][:, :6]  # Jan..Jun 2024
status = np.where(good.min(1) >= .6, 0, np.where(good.max(1) > 0, 1, 2))  # 0 in service, 1 unreliable, 2 no data
in_slice = np.isin(S.id.values, ids); okxy = S.utm_x.notna().values & S.utm_y.notna().values
flow = np.load(f'{P}/data/gomo/slice_h1_c500_dense/flow.npy').astype(float); flow[flow == 0] = np.nan; mflow = np.nanmean(flow, 0)
CLASS = [('motorway', {'motorway', 'motorway_link', 'trunk', 'trunk_link'}, 1.1, '#5a5a5a'),
         ('primary', {'primary', 'primary_link'}, .7, '#8c8c8c'),
         ('secondary / tertiary', {'secondary', 'secondary_link', 'tertiary', 'tertiary_link'}, .4, '#b4b4b4'),
         ('other streets', None, .15, '#dcdcdc')]
segs = [np.asarray(gm.coords)[:, :2] for gm in geom]; hw = E.hw.astype(str).values


def draw_roads(ax, bbox=None, scale=1.0, minor=True):
    for name, cls, lw, col in reversed(CLASS):
        if cls is None and not minor: continue
        m = ~np.isin(hw, sorted(set().union(*[c for _, c, _, _ in CLASS if c]))) if cls is None else np.isin(hw, sorted(cls))
        L = [segs[i] for i in np.nonzero(m)[0]]
        if bbox is not None:
            x0, x1, y0, y1 = bbox
            L = [s for s in L if (s[:, 0].max() > x0) & (s[:, 0].min() < x1) & (s[:, 1].max() > y0) & (s[:, 1].min() < y1)]
        ax.add_collection(LineCollection(L, colors=col, linewidths=lw * scale, capstyle='round', zorder=1))


def scalebar(ax, length, label, loc=(.06, .06)):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); X = x0 + loc[0] * (x1 - x0); Y = y0 + loc[1] * (y1 - y0); hh = (y1 - y0) * .012
    ax.add_patch(Rectangle((X - (x1 - x0) * .02, Y - (y1 - y0) * .025), length + (x1 - x0) * .04, (y1 - y0) * .085, fc='white', ec='none', alpha=.85, zorder=6))
    ax.add_patch(Rectangle((X, Y), length / 2, hh, fc=INK, ec=INK, lw=.5, zorder=7))
    ax.add_patch(Rectangle((X + length / 2, Y), length / 2, hh, fc='white', ec=INK, lw=.5, zorder=7))
    ax.text(X + length / 2, Y + hh * 1.8, label, ha='center', va='bottom', fontsize=6.5, zorder=7)


def north(ax, loc=(.94, .87)):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); X = x0 + loc[0] * (x1 - x0); Y = y0 + loc[1] * (y1 - y0); h = (y1 - y0) * .06
    ax.add_patch(FancyArrowPatch((X, Y - h), (X, Y), arrowstyle='-|>', mutation_scale=8, color=INK, lw=.8, zorder=7))
    ax.text(X, Y + h * .15, 'N', ha='center', va='bottom', fontsize=7, fontweight='bold', zorder=7)


def clean_axes(ax):
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#999999'); s.set_linewidth(.5)


PAD_B = 350; BB = (xy[:, 0].min() - PAD_B, xy[:, 0].max() + PAD_B, xy[:, 1].min() - PAD_B, xy[:, 1].max() + PAD_B)
STAT = [(2, '#c9c9c9', 'x', 3), (1, '#f0a500', 'o', 2.4), (0, '#257de0', 'o', 2.4)]
STAT_LAB = {0: 'in service', 1: 'unreliable (<60 % valid in some month)', 2: 'no valid data'}


def panel_city(ax, title=True):
    sx, sy = S.utm_x.values, S.utm_y.values; m = okxy
    x0, x1 = np.percentile(sx[m], [.5, 99.5]); y0, y1 = np.percentile(sy[m], [.5, 99.5]); pad = 1200
    bb = (x0 - pad, x1 + pad, y0 - pad, y1 + pad); draw_roads(ax, bb, scale=.8)
    for st, col, mk, sz in STAT:
        k = m & (status == st) & ~in_slice
        ax.scatter(sx[k], sy[k], s=sz, c=col, marker=mk, lw=.35 if mk == 'x' else 0, zorder=3)
    ax.scatter(sx[in_slice], sy[in_slice], s=2.4, c='#00866b', lw=0, zorder=4)
    ax.add_patch(Rectangle((BB[0], BB[2]), BB[1] - BB[0], BB[3] - BB[2], fill=False, ec=INK, lw=.9, zorder=5))
    ax.text(BB[1], BB[3] + 250, '(b)', ha='right', va='bottom', fontsize=7, fontweight='bold', zorder=5)
    ax.set_xlim(bb[0], bb[1]); ax.set_ylim(bb[2], bb[3]); clean_axes(ax); scalebar(ax, 5000, '5 km'); north(ax)
    if title: ax.set_title(f'(a) Madrid: {okxy.sum():,} GO-MO detectors', loc='left')


def panel_area(ax, title=True):
    draw_roads(ax, BB, scale=1.3)
    L = [np.array([xy[i], xy[j]]) for i, j in np.argwhere(A)]
    ax.add_collection(LineCollection(L, colors='#d63031', linewidths=.35, alpha=.45, zorder=2))
    for i, j in np.argwhere(A):  # small arrow head at 70 % of each edge = driving direction
        p = xy[i] + .62 * (xy[j] - xy[i]); q = xy[i] + .7 * (xy[j] - xy[i])
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=3.2, lw=0, color='#d63031', alpha=.8, zorder=3))
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=mflow, s=8, cmap='viridis', norm=matplotlib.colors.LogNorm(vmin=max(np.nanmin(mflow), 30), vmax=np.nanmax(mflow)),
                    edgecolor='white', lw=.3, zorder=4)
    ax.set_xlim(BB[0], BB[1]); ax.set_ylim(BB[2], BB[3]); clean_axes(ax); scalebar(ax, 1000, '1 km'); north(ax)
    cax = ax.inset_axes([.6, .045, .34, .022]); cb = plt.colorbar(sc, cax=cax, orientation='horizontal')
    cax.add_patch(Rectangle((-.06, -1.6), 1.12, 5.4, transform=cax.transAxes, fc='white', ec='none', alpha=.85, zorder=-1, clip_on=False))
    cb.set_label('detector mean flow (veh/h)', fontsize=6, labelpad=1.5); cb.ax.xaxis.set_label_position('top'); cb.ax.tick_params(labelsize=5.5, length=2); cb.outline.set_linewidth(.4)
    if title: ax.set_title(f'(b) Study area: {len(xy)} detectors, {A.sum():,} edges', loc='left')


def legend_handles():
    road = [Line2D([], [], color=c, lw=lw * 1.6, label=n) for n, _, lw, c in CLASS[:3]]
    det = [Line2D([], [], ls='', marker=mk, color=col, mfc=col, ms=3.2 if mk == 'o' else 3.5, mew=.6, label=f'{STAT_LAB[st]} ({((status == st) & okxy & ~in_slice).sum():,})')
           for st, col, mk, _ in reversed(STAT)]
    sel = [Line2D([], [], ls='', marker='o', color='#00866b', ms=3.2, label=f'selected for the study area ({in_slice.sum()})'),
           Line2D([], [], color='#d63031', lw=.9, marker='>', ms=3, label='directed edge of the sensor graph')]
    return road, det, sel


U = A | A.T; deg = U.sum(1)
Dm = np.where(A, D, np.inf); Dm = np.minimum(Dm, Dm.T); nn = Dm.min(1); el = D[A]


def panel_stats(a1, a2):
    bins = np.linspace(0, 3000, 31)
    a1.hist(el, bins, color='#d63031', alpha=.7, label=f'edge length (median {np.median(el):.0f} m)')
    a1.hist(nn[np.isfinite(nn)], bins, histtype='step', color=INK, lw=1, label=f'nearest road neighbour (median {np.median(nn[np.isfinite(nn)]):.0f} m)')
    a1.set_xlabel('road distance between detectors (m)'); a1.set_ylabel('count'); a1.legend(fontsize=6, frameon=False)
    a1.set_title('(c) Distances along the road', loc='left')
    k = np.bincount(deg); a2.bar(np.arange(len(k)), k, color='#257de0', width=.8)
    a2.set_xlabel('road neighbours per detector (in + out)'); a2.set_ylabel('detectors'); a2.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    a2.axvline(np.median(deg), color=INK, lw=.7, ls='--'); a2.text(np.median(deg) + .3, k.max() * .95, f'median {np.median(deg):.0f}', fontsize=6.5, va='top')
    a2.set_title('(d) Graph degree', loc='left')
    for a in (a1, a2):
        a.spines[['top', 'right']].set_visible(False); a.tick_params(labelsize=6.5)


# ---------------- combined figure
fig = plt.figure(figsize=(7.2, 6.3))
gs = fig.add_gridspec(3, 2, height_ratios=[1, .15, .42], hspace=.2, wspace=.06)
axA = fig.add_subplot(gs[0, 0]); panel_city(axA); axB = fig.add_subplot(gs[0, 1]); panel_area(axB)
road, det, sel = legend_handles(); lg = fig.add_subplot(gs[1, :]); lg.axis('off')
l1 = lg.legend(handles=road, title='OSM road class', loc='upper left', bbox_to_anchor=(0, 1), fontsize=6, title_fontsize=6.3, frameon=False, alignment='left')
lg.add_artist(l1)
l2 = lg.legend(handles=det, title='GO-MO detectors, Jan–Jun 2024', loc='upper left', bbox_to_anchor=(.22, 1), fontsize=6, title_fontsize=6.3, frameon=False, alignment='left')
lg.add_artist(l2)
lg.legend(handles=sel, title='Study area h1_c500_dense', loc='upper left', bbox_to_anchor=(.62, 1), fontsize=6, title_fontsize=6.3, frameon=False, alignment='left')
gsc = gs[2, :].subgridspec(1, 2, wspace=.28); panel_stats(fig.add_subplot(gsc[0]), fig.add_subplot(gsc[1]))
for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/fig_dataset_map.{ext}', bbox_inches='tight')
plt.close(fig)
# ---------------- standalone panels (no panel letters)
for nm, fn in [('city', panel_city), ('area', panel_area)]:
    fig = plt.figure(figsize=(5.2, 5.9)); gs = fig.add_gridspec(2, 1, height_ratios=[1, .16], hspace=.04)
    ax = fig.add_subplot(gs[0]); fn(ax, title=False); lg = fig.add_subplot(gs[1]); lg.axis('off')
    hs = (road + det + sel[:1]) if nm == 'city' else (road + [Line2D([], [], ls='', marker='o', color='#21918c', ms=4, label=f'detector ({len(xy)}), colour = mean flow'), sel[1]])
    lg.legend(handles=hs, loc='upper center', ncol=2, fontsize=6.3, frameon=False)
    for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/fig_dataset_map_{nm}.{ext}', bbox_inches='tight')
    plt.close(fig)
print('status counts', np.bincount(status[okxy]), 'slice', in_slice.sum(), 'edges', A.sum(), 'median edge', np.median(el), 'median nn', np.median(nn[np.isfinite(nn)]))
