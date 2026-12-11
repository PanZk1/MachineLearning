# HOOK for 108 (EVAL_ONLY=1 HOOK=scripts/116_dump_hook.py): dump per-sample predictions for reviewer analyses (116/117).
# Per source (val: train-donor mtr0 on wva; test: clean S0 + real-outage mte0..2 on wte):
#   y (fused), A, B, g (gate only)  (W,H,N) float32; lab (W,N) int8 = 108 strata; plus target / profile / window times.
import numpy as np, torch
OUTD = f'{P}/scratch/review'; os.makedirs(OUTD, exist_ok=True)
def dump(ws, src):
    model.eval(); d = {k: [] for k in ('y', 'A', 'B', 'g', 'lab', 'tgt', 'prof')}
    with torch.no_grad():
        for b in range(0, len(ws), 16):
            w = ws[b:b + 16]; h, t, sm, ctx = src.get(w); td = torch.zeros(len(w), N, dtype=torch.bool, device=dev) | hm[None]
            with amp(): o = model(h, t, sm, ctx, td)
            for k in ('y', 'A', 'B', 'g'):
                if k in o: d[k].append(o[k].cpu().numpy().astype(np.float32))
            d['lab'].append(strata(src, t, sm, td).cpu().numpy().astype(np.int8))
            d['tgt'].append(target(t).cpu().numpy()); d['prof'].append(Pt[t[:, None] + off_y].cpu().numpy())
    return {k: np.concatenate(v) for k, v in d.items() if v}
out = {'t_te': tt[wte], 't_va': tt[wva]}
for name, ws, src in [('S0', wte, clean)] + [(f'te{k}', wte, Src(f'{CACHE}_mte{k}', 'te')) for k in EVSEEDS] + [('va', wva, Src(f'{CACHE}_mtr0', 'tr'))]:
    r = dump(ws, src); print(name, {k: v.shape for k, v in r.items()}, flush=True)
    for k, v in r.items():
        if k in ('tgt', 'prof') and name not in ('S0', 'va'): continue
        out[f'{name}|{k}'] = v
    del src
np.savez(f'{OUTD}/{RUN}.npz', **out); print('saved', f'{OUTD}/{RUN}.npz', flush=True)
