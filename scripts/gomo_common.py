"""Shared GO-MO helpers: OSM road network (RNG) as flat directed-edge arrays, sensor table, text normalisation."""
import re, pickle, unicodedata, collections, numpy as np, pandas as pd
from shapely.geometry import LineString

P = '/home/pzhou27/project/ML_task'
# traffic stays on the arterial network; residential streets would make every intersection a branch
MAIN = {'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link', 'secondary', 'secondary_link',
        'tertiary', 'tertiary_link'}
HW_RANK = {h: i for i, h in enumerate(['motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link',
                                       'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'unclassified',
                                       'residential', 'living_street', 'service', 'busway'])}
BEAR = {'N-S': 180, 'S-N': 0, 'E-O': 270, 'O-E': 90, 'NO-SE': 135, 'SE-NO': 315, 'NE-SO': 225, 'SO-NE': 45}
TOK = re.compile(r'(?<![A-Z])(NO-SE|SE-NO|NE-SO|SO-NE|N-S|S-N|E-O|O-E)(?![A-Z])')


def first(x): return x[0] if isinstance(x, list) else x


def num(x):
    x = first(x)
    try: return float(str(x).split(';')[0])
    except (TypeError, ValueError): return np.nan


def norm(s): return unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().strip()


def load_rng():
    """Edges enumerated in R.edges(keys=True) order (stable for the pickle) -> dict of arrays + geometry list."""
    R = pickle.load(open(f'{P}/data/gomo/raw/road-network-graph.pkl', 'rb'))
    rows, geom = [], []
    for u, v, k, d in R.edges(keys=True, data=True):
        g = d.get('geometry') or LineString([(R.nodes[u]['x'], R.nodes[u]['y']), (R.nodes[v]['x'], R.nodes[v]['y'])])
        nm = d.get('name'); hw = first(d.get('highway'))
        rows.append(dict(u=u, v=v, k=k, length=d['length'], hw=hw, main=hw in MAIN, hw_rank=HW_RANK.get(hw, 15),
                         names=[norm(x) for x in (nm if isinstance(nm, list) else [nm]) if x is not None],
                         oneway=bool(d.get('oneway')), lanes=num(d.get('lanes')), maxspeed=num(d.get('maxspeed')),
                         tunnel=d.get('tunnel') is not None, bridge=d.get('bridge') is not None,
                         roundabout=d.get('junction') is not None,
                         m30=any('M-30' in str(r) for r in (d.get('ref') if isinstance(d.get('ref'), list) else [d.get('ref')]))))
        geom.append(g)
    E = pd.DataFrame(rows)
    return R, E, geom


def load_sensors():
    S = pd.read_csv(f'{P}/data/gomo/raw/traffic_sensors.csv')
    S['token'] = [m.group(1) if (m := TOK.search(str(n).upper())) else None for n in S.name]
    S['osm_norm'] = [norm(x) if isinstance(x, str) else None for x in S.osm_name]
    return S


def tangent(g, s):
    a, b = g.interpolate(max(s - 5, 0)), g.interpolate(min(s + 5, g.length))
    t = np.array([b.x - a.x, b.y - a.y]); return t / (np.linalg.norm(t) + 1e-9)


def bearing(t): return (np.degrees(np.arctan2(t[0], t[1])) + 360) % 360


def angdiff(a, b): return abs((a - b + 180) % 360 - 180)
