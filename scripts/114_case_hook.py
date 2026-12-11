"""Runs INSIDE scripts/108_dual_gate.py (EVAL_ONLY=1 HOOK=scripts/114_case_hook.py): uses its globals (model, Src, CACHE,
wte, N, hm, target, Pt, off_y, amp, dev, RUN, P, strata). For each test donor mask te0..te2 and the candidate detectors of
114_case_candidates.py, saves per test forecast origin: time step t, target, forecast y (and path A, path B, gate g when
the model has them), calendar profile, input-missing flags and the state label.  -> results/case/case_<RUN>_te<MS>.npz"""
import json, numpy as np, torch
for ms in (0, 1, 2):
    cand = json.load(open(f'{P}/results/case/cand_te{ms}.json'))
    cs = sorted(set(c['sensor'] for c in cand))
    if not cs: continue
    ci = torch.as_tensor(cs, device=dev); src = Src(f'{CACHE}_mte{ms}', 'te'); model.eval(); acc = {}
    with torch.no_grad():
        for b in range(0, len(wte), 16):
            w = wte[b:b + 16]; h, t, sm, ctx = src.get(w)
            td = torch.zeros(len(w), N, dtype=torch.bool, device=dev) | hm[None]
            with amp(): o = model(h, t, sm, ctx, td)
            rec = dict(t=t, Y=target(t)[:, :, ci], prof=Pt[t[:, None] + off_y][:, :, ci], miss=sm[:, ci], lab=strata(src, t, sm, td)[:, ci])
            for k in ('y', 'A', 'B', 'g'):
                if k in o: rec[k] = o[k][:, :, ci]
            for k, v in rec.items(): acc.setdefault(k, []).append(v.float().cpu().numpy() if v.dtype != torch.bool else v.cpu().numpy())
    np.savez_compressed(f'{P}/results/case/case_{RUN}_te{ms}.npz', sensors=np.array(cs), **{k: np.concatenate(v) for k, v in acc.items()})
    print('wrote', f'case_{RUN}_te{ms}.npz', {k: np.concatenate(v).shape for k, v in acc.items()}, flush=True)
