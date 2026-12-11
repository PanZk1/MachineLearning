"""Candidates for the single-detector outage case (slide 3, fig15). CPU only.
Rule (fixed before looking at any forecast): under TEST donor mask te<MS> (109 assignment), a detector qualifies if its
donor has ONE outage run of 24-96 h that starts >= 1 day after the test period starts and ends >= 1 day before it ends,
the donor has data in the day before (<= 5% missing) and mostly in the day after (<= 20% missing), so the case shows
normal -> outage -> recovery, and the detector's own true flow (the forecast target) is present for >= 95% of
[start - 1 day, end + 1 day].
Writes results/case/cand_te<MS>.json: list of {sensor, start, end, hours}. Usage: 114_case_candidates.py [MS=0]"""
import sys, json, numpy as np
P = '/home/pzhou27/project/ML_task'; S = f'{P}/data/gomo/slice_h1_c500_dense'; MS = int(sys.argv[1]) if len(sys.argv) > 1 else 0
V = np.load(f'{S}/flow.npy', mmap_mode='r'); T, N = V.shape; VA = int(T * .8); DAY = 96
bank = np.load(f'{S}/realmask_bank.npz'); asg = np.load(f'{S}/sundial_L336_s4_mte{MS}_assign.npy')
B = bank['bad_te'][:, asg]
out = []
for i in range(N):
    b = B[VA:, i].astype(np.int8); d = np.diff(np.r_[0, b, 0]); st = np.nonzero(d == 1)[0] + VA; en = np.nonzero(d == -1)[0] + VA
    for s, e in zip(st, en):
        L = e - s
        if not (DAY <= L <= 4 * DAY) or s < VA + DAY or e > T - DAY - 12: continue
        if B[s - DAY:s, i].mean() > .05 or B[e:e + DAY, i].mean() > .20: continue
        cov = (np.asarray(V[s - DAY:e + DAY, i]) > 0).mean()
        if cov >= .95: out.append(dict(sensor=int(i), start=int(s), end=int(e), hours=L / 4, own_cov=float(cov)))
json.dump(out, open(f'{P}/results/case/cand_te{MS}.json', 'w'), indent=1)
print(len(out), 'candidates;', sorted(set(o['sensor'] for o in out))[:40], [o['hours'] for o in out][:40])
