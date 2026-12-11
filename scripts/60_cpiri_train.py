"""CPiRi on a GO-MO slice, trained END-TO-END with live Sundial (no cached hidden states), following the official
runner (JasonStraka/CPiRi, baselines/CPiRi/{arch,runner,METR-LA_LTSF}.py):
  model   : Sundial-base-128m (pretrained) encodes each channel's history separately -> last-token hidden (768)
            -> 4-layer PE-free TransformerEncoder over the N channel tokens (spatial module, the only place channels
            interact) -> Sundial's pretrained flow-matching head samples the forecast per channel.
  loss    : masked MAE of ONE flow sample (gradient through the 50-step Euler sampler, checkpointed per step).
  schedule: Adam lr 1e-3 wd 1e-5, MultiStepLR [1,10,25,40] x0.5, grad clip 3; Sundial frozen for epochs < FT,
            then the whole Sundial backbone is unfrozen (official fintune_EPOCHS) = full end-to-end backprop.
  shuffle : channel order randomly permuted every batch (official SHUFFLENODES; PE-free -> equivariant anyway);
            SUBSET=1 additionally trains on a random channel subset of size [N/2, N) (official rand_index branch).
  eval    : mean of 20 flow samples (official); here NS env (default 8) to save time.
Input L=336 steps (3.5 days at 15 min), output H steps (default 12 = 3 h, same test windows as DCRNN).
Data: same 70/10/20 chronological split as 40_train_dcrnn.py; zeros = missing (masked in loss/metrics).
Env: EPOCHS=12 FT=6 BS=2 H=12 L=336 NS=8 SUBSET=0 MAXB=0 TRSTRIDE=1 AMP=1 (bf16 autocast)
Usage: 60_cpiri_train.py SLICE_TAG SEED   -> results/cpiri/<TAG>_s<SEED>.{pt,json}"""
import os, sys, time, json, numpy as np, torch, torch.nn as nn
from torch.utils.checkpoint import checkpoint
P = '/home/pzhou27/project/ML_task'; C = f'{P}/ext/CPiRi'; sys.path.insert(0, C)
from baselines.Sundial.arch.modeling_sundial import SundialForPrediction
from baselines.Sundial.arch.configuration_sundial import SundialConfig
from safetensors.torch import load_model
TAG, SEED = sys.argv[1], int(sys.argv[2]); env = lambda k, d: type(d)(os.environ.get(k, d))
EPOCHS, FT, BS, H, L, NS = env('EPOCHS', 12), env('FT', 6), env('BS', 2), env('H', 12), env('L', 336), env('NS', 8)
SUBSET, MAXB, TRSTRIDE, AMP = env('SUBSET', 0), env('MAXB', 0), env('TRSTRIDE', 1), env('AMP', 1)
RUN = os.environ.get('RUN', f'{TAG}_s{SEED}'); os.makedirs(f'{P}/results/cpiri', exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED); dev = 'cuda'

cfg = SundialConfig.from_pretrained(f'{C}/baselines/Sundial/arch'); sund = SundialForPrediction(cfg)
load_model(sund, f'{C}/baselines/Sundial/ckpt/model.safetensors'); sund.to(dev); sund.requires_grad_(False)
sund.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})  # memory once unfrozen
enc, head = sund.model, sund.flow_loss
spatial = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=cfg.hidden_size, nhead=cfg.num_attention_heads,
          dim_feedforward=cfg.intermediate_size, batch_first=True, norm_first=True, activation='gelu', dropout=0.3),
          num_layers=4, enable_nested_tensor=False, norm=nn.LayerNorm(cfg.hidden_size)).to(dev)

V = np.load(f'{P}/data/gomo/slice_{TAG}/flow.npy').astype(np.float32); T, N = V.shape
TR, VA = int(T * .7), int(T * .8); mean, std = float(V[:TR][V[:TR] > 0].mean()), float(V[:TR][V[:TR] > 0].std())
Vt = torch.tensor(V, device=dev); Zt = torch.where(Vt > 0, (Vt - mean) / std, 0.0)
# window ends at t (input t-L+1..t), targets t+1..t+H; DCRNN's test windows = t-11 >= VA, here require t-L+1 >= 0
idx = np.arange(L - 1, T - H); itr = idx[idx + H < TR][::TRSTRIDE]; iva = idx[(idx - 11 >= TR) & (idx + H < VA)]; ite = idx[idx - 11 >= VA]
off_x = torch.arange(-L + 1, 1, device=dev); off_y = torch.arange(1, H + 1, device=dev)


def sample(z, train):
    if not train:  # official: mean of several samples
        return head.sample(z, NS).mean(1)
    noise = torch.randn(z.shape[0], head.in_channels, device=dev); x = noise; n = head.num_sampling_steps
    for i in range(n):  # identical Euler sampler to FlowLoss.sample(num_samples=1), checkpointed per step
        t = torch.full((x.shape[0],), i / n, device=dev)
        x = x + (checkpoint(head.net, x, t * 1000, z, use_reentrant=False) - noise) / n
    return x


FROZEN = [True]


def forward(ix, train, keep=None):
    ix = torch.as_tensor(ix, device=dev); x = Zt[ix[:, None] + off_x]  # (B, L, N)
    B = x.shape[0]; perm = torch.randperm(N, device=dev) if train else torch.arange(N, device=dev)
    x = x[:, :, perm].transpose(1, 2).reshape(B * N, L)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(AMP)):
        with torch.set_grad_enabled(train and FROZEN[0] is False):  # frozen stage: no graph through Sundial
            h = enc(x).last_hidden_state[:, -1, :].reshape(B, N, -1)
        kpm = None if keep is None else ~keep[:, perm]
        z = spatial(h, src_key_padding_mask=kpm).reshape(B * N, -1)
    out = sample(z.float(), train)[:, :H].reshape(B, N, H).transpose(1, 2) * std + mean  # (B, H, N)
    inv = torch.argsort(perm); return out[:, :, inv]


def mmae(p, y, keep=None):
    m = (y != 0).float()
    if keep is not None: m = m * keep[:, None, :].float()
    return (torch.abs(p - y) * m).sum() / m.sum().clamp_min(1)


def evaluate(ix):
    spatial.eval(); enc.eval(); Pr, Y = [], []
    with torch.no_grad():
        for b in range(0, len(ix), 8):
            Pr.append(forward(ix[b:b + 8], False)); Y.append(Vt[torch.as_tensor(ix[b:b + 8], device=dev)[:, None] + off_y])
    Pr, Y = torch.cat(Pr), torch.cat(Y); res = {}
    for h_, nm in [(0, '15'), (1, '30'), (3, '60'), (11, '180')]:
        if h_ < H: m = Y[:, h_] != 0; res[f'MAE@{nm}'] = (Pr[:, h_] - Y[:, h_])[m].abs().mean().item()
    res['MAE_all'] = (Pr - Y)[Y != 0].abs().mean().item(); return res


params = list(spatial.parameters())
opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-5); sched = torch.optim.lr_scheduler.MultiStepLR(opt, [1, 10, 25, 40], 0.5)
print(f'{RUN}: N={N} T={T} windows tr/va/te {len(itr)}/{len(iva)}/{len(ite)} L={L} H={H} BS={BS} FT={FT} '
      f'EPOCHS={EPOCHS} SUBSET={SUBSET} gpu={torch.cuda.get_device_name()}', flush=True)
t0, best, hist = time.time(), 1e9, []
for ep in range(EPOCHS):
    if ep == FT:  # official fintune_EPOCHS: unfreeze the whole Sundial backbone -> end-to-end
        enc.requires_grad_(True); FROZEN[0] = False; opt.add_param_group({'params': list(enc.parameters()), 'lr': opt.param_groups[0]['lr']})
        print(f'ep {ep}: Sundial backbone unfrozen ({sum(p.numel() for p in enc.parameters()) / 1e6:.0f}M params)', flush=True)
    spatial.train(); enc.train(ep >= FT); perm = np.random.permutation(itr); ls = []; te0 = time.time()
    for b in range(0, len(perm) - BS + 1, BS):
        ix = perm[b:b + BS]; y = Vt[torch.as_tensor(ix, device=dev)[:, None] + off_y]; keep = None
        if SUBSET:
            k = np.random.randint(N // 2, N); keep = torch.zeros(len(ix), N, dtype=torch.bool, device=dev); keep[:, torch.randperm(N, device=dev)[:k]] = True
        loss = mmae(forward(ix, True, keep), y, keep); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 3.0); opt.step(); ls.append(loss.item())
        if MAXB and len(ls) == MAXB:
            torch.cuda.synchronize(); dt = (time.time() - te0) / MAXB
            print(f'TIMING ep{ep} {dt:.2f}s/batch -> {dt * len(itr) / BS / 3600:.2f} h/epoch, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
            if ep >= FT or FT >= EPOCHS: sys.exit()
            break
        if len(ls) % 500 == 0: print(f'  ep{ep} step {len(ls)} loss {np.mean(ls[-500:]):.2f} {time.time() - t0:.0f}s', flush=True)
    sched.step(); va = evaluate(iva); hist.append(dict(ep=ep, train=float(np.mean(ls)), **va, t=time.time() - t0))
    print(f'ep {ep} train {np.mean(ls):.2f} val {va["MAE_all"]:.2f} {va} ({time.time() - te0:.0f}s)', flush=True)
    if va['MAE_all'] < best:
        best = va['MAE_all']; torch.save({'spatial': spatial.state_dict(), 'enc': enc.state_dict() if ep >= FT else None}, f'{P}/results/cpiri/{RUN}.pt')
ck = torch.load(f'{P}/results/cpiri/{RUN}.pt'); spatial.load_state_dict(ck['spatial'])
if ck['enc'] is not None: enc.load_state_dict(ck['enc'])
te = evaluate(ite); print('TEST', te, flush=True)
json.dump(dict(run=RUN, slice=TAG, seed=SEED, N=N, L=L, H=H, BS=BS, FT=FT, EPOCHS=EPOCHS, SUBSET=SUBSET,
               mean=mean, std=std, best_val=best, test=te, hist=hist), open(f'{P}/results/cpiri/{RUN}.json', 'w'), indent=1)
