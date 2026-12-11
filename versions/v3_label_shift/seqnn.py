"""GPU sequence model for Dark Fleet: Conv + Transformer over pings, domain-adversarial (AS vs BB), noise-robust loss.
Run with the CUDA venv from dark-fleet-round2:
  python versions/v3_label_shift/seqnn.py --tag nn1 [--folds 0,1,2,3,4] [--epochs 30]
Writes artifacts/oof_{tag}.npy (train, 5-fold OOF), artifacts/ptest_{tag}.npy, artifacts/punl_{tag}.npy
"""
import argparse, math, time, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

D = 'artifacts/seq'
ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='nn1')
ap.add_argument('--folds', default='0,1,2,3,4')
ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--wd', type=float, default=0.05)
ap.add_argument('--d', type=int, default=128)
ap.add_argument('--layers', type=int, default=3)
ap.add_argument('--ls', type=float, default=0.1, help='label smoothing')
ap.add_argument('--dann', type=float, default=0.1, help='max gradient-reversal weight (0 = off)')
ap.add_argument('--pdrop', type=float, default=0.4, help='max ping-dropout rate in augmentation')
ap.add_argument('--static', default='all', choices=['all', 'none'])
ap.add_argument('--sdrop', type=float, default=0.2, help='static feature dropout')
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
dev = 'cuda'
torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
CH = list(np.load(f'{D}/channels.npy'))
iSOG, iCS, iCC = CH.index('sog'), CH.index('cog_s'), CH.index('cog_c')


def load(split):
    x = torch.from_numpy(np.load(f'{D}/{split}_x.npy')).to(dev)                    # fp16 [N,L,C]
    t = torch.from_numpy(np.load(f'{D}/{split}_txy.npy')).to(dev)                  # fp32 [N,L,3]
    n = torch.from_numpy(np.load(f'{D}/{split}_len.npy').astype(np.int64)).to(dev)
    s = torch.from_numpy(np.load(f'{D}/{split}_static.npy')).to(dev)
    return x, t, n, s


TR, UN, TE = load('train'), load('unlabelled'), load('test')
y_all = np.load(f'{D}/y_train.npy')
Y = torch.from_numpy(y_all).to(dev)
K = 18
L = TR[0].shape[1]
S_IN = TR[3].shape[1] if args.static == 'all' else 1
print('train', tuple(TR[0].shape), 'static', S_IN, flush=True)


def derive(x, txy, mask):
    """Neighbour-dependent features computed after augmentation so they stay consistent."""
    x = x.float()
    t, px, py = txy[..., 0], txy[..., 1], txy[..., 2]
    prev = lambda a: torch.cat([a[:, :1], a[:, :-1]], 1)
    dt = (t - prev(t)).clamp(min=0)
    dx, dy = px - prev(px), py - prev(py)
    d = torch.sqrt(dx * dx + dy * dy + 1e-9)
    sog = x[..., iSOG] * 10
    has = (dt > 0).float()
    impl = (d / 1.852) / dt.clamp(min=1 / 60) * has
    ratio = torch.log((impl + 0.5) / (sog + 0.5)).clamp(-3, 3) / 3 * has
    cs, cc = x[..., iCS], x[..., iCC]
    pcs, pcc = prev(cs), prev(cc)
    dcs, dcc = cs * pcc - cc * pcs, cc * pcc + cs * pcs
    mv = (d > 0.05).float()
    ux, uy = dx / d * mv, dy / d * mv
    mdot, mcross = ux * cs + uy * cc, ux * cc - uy * cs
    r = torch.log1p(torch.sqrt(px * px + py * py)) / 5
    tl = (t * mask).max(1, keepdim=True).values.clamp(min=1e-3)
    per = [torch.sin(2 * math.pi * t / P) for P in (2, 6, 12, 24)] + [torch.cos(2 * math.pi * t / P) for P in (2, 6, 12, 24)]
    der = torch.stack([torch.log1p(dt * 60) / 5, (dt > 1).float(), (dt > 3).float(), torch.log1p(d) / 3,
                       impl.clamp(0, 40) / 10, ratio, (sog - prev(sog)) / 5 * has, dcs * has, dcc * has, mdot, mcross, r, t / tl] + per, -1)
    out = torch.cat([x, der], -1)
    return out * mask[..., None]


C_IN = len(CH) + 21


def augment(x, txy, lens, pmax):
    B = x.shape[0]
    ar = torch.arange(x.shape[1], device=dev)[None]
    valid = ar < lens[:, None]
    # random contiguous crop (half of the batch), keep 70-100% of the track
    crop = torch.rand(B, device=dev) < 0.5
    frac = torch.empty(B, device=dev).uniform_(0.7, 1.0)
    ln = torch.where(crop, (frac * lens).ceil().long().clamp(min=2), lens)
    st = ((lens - ln + 1).float() * torch.rand(B, device=dev)).floor().long()
    valid = valid & (ar >= st[:, None]) & (ar < (st + ln)[:, None])
    # ping dropout, rate ~ U(0, pmax)
    pd_ = torch.rand(B, 1, device=dev) * pmax
    keep = valid & ((torch.rand(valid.shape, device=dev) > pd_) | (ar == st[:, None]))
    key = torch.where(keep, ar, ar + x.shape[1])
    order = key.argsort(1)
    x = x.gather(1, order[..., None].expand(-1, -1, x.shape[2]))
    txy = txy.gather(1, order[..., None].expand(-1, -1, 3))
    nl = keep.sum(1)
    txy = txy - txy[:, :1]
    return x, txy, nl


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class ConvBlock(nn.Module):
    def __init__(self, d, dil):
        super().__init__()
        self.c = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil)
        self.n = nn.LayerNorm(d)

    def forward(self, h, mask):
        z = self.c((h * mask[..., None]).transpose(1, 2)).transpose(1, 2)
        return h + F.gelu(self.n(z))


class Net(nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(C_IN, d), nn.GELU(), nn.Linear(d, d))
        self.convs = nn.ModuleList([ConvBlock(d, k) for k in (1, 2, 4)])
        el = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True, activation='gelu')
        self.tr = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
        self.att = nn.Linear(d, 1)
        self.stat = nn.Sequential(nn.Dropout(args.sdrop), nn.Linear(S_IN, 192), nn.GELU(), nn.Dropout(0.3), nn.Linear(192, 96))
        self.head = nn.Sequential(nn.LayerNorm(3 * d + 96), nn.Linear(3 * d + 96, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, K))
        self.dom = nn.Sequential(nn.Linear(3 * d, 128), nn.GELU(), nn.Linear(128, 1))

    def pool(self, x, txy, lens):
        Lb = int(lens.max())
        x, txy = x[:, :Lb], txy[:, :Lb]
        mask = (torch.arange(Lb, device=dev)[None] < lens[:, None]).float()
        h = self.inp(derive(x, txy, mask))
        for c in self.convs:
            h = c(h, mask)
        h = self.tr(h, src_key_padding_mask=mask == 0)
        m = mask[..., None]
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = (h + (m - 1) * 1e4).max(1).values
        a = self.att(h).squeeze(-1).masked_fill(mask == 0, -1e4).softmax(1)
        att = (h * a[..., None]).sum(1)
        return torch.cat([mean, mx, att], 1)

    def forward(self, x, txy, lens, s):
        z = self.pool(x, txy, lens)
        return self.head(torch.cat([z, self.stat(s)], 1)), z


def static_of(T, idx):
    return T[3][idx] if args.static == 'all' else torch.zeros(len(idx), 1, device=dev)


@torch.no_grad()
def predict(model, T, idx_all, bs=512):
    model.eval()
    out = []
    for i in range(0, len(idx_all), bs):
        idx = idx_all[i:i + bs]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lo, _ = model(T[0][idx], T[1][idx], T[2][idx], static_of(T, idx))
        out.append(lo.float().softmax(1))
    return torch.cat(out).cpu().numpy()


def run_fold(k, tr_idx, va_idx):
    torch.manual_seed(args.seed * 100 + k)
    model = Net(args.d, args.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(tr_idx) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    tr_t = torch.from_numpy(tr_idx).to(dev)
    va_t = torch.from_numpy(va_idx).to(dev)
    bb_n = UN[0].shape[0] + TE[0].shape[0]
    best, best_state, step = 1e9, None, 0
    yv = y_all[va_idx]
    for ep in range(args.epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        t0 = time.time(); tl = 0
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            x, txy, nl = augment(TR[0][idx], TR[1][idx], TR[2][idx], args.pdrop)
            p = step / steps
            lam = args.dann * (2 / (1 + math.exp(-10 * p)) - 1)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lo, z = model(x, txy, nl, static_of(TR, idx))
                loss = F.cross_entropy(lo.float(), Y[idx], label_smoothing=args.ls)
                if args.dann > 0:
                    j = torch.randint(0, bb_n, (len(idx),), device=dev)
                    ju, jt = j[j < UN[0].shape[0]], j[j >= UN[0].shape[0]] - UN[0].shape[0]
                    xb = torch.cat([UN[0][ju], TE[0][jt]]); tb = torch.cat([UN[1][ju], TE[1][jt]]); nb = torch.cat([UN[2][ju], TE[2][jt]])
                    zb = model.pool(xb, tb, nb)
                    zz = GRL.apply(torch.cat([z, zb]), lam)
                    dl = model.dom(zz).squeeze(-1).float()
                    dy = torch.cat([torch.zeros(len(z), device=dev), torch.ones(len(zb), device=dev)])
                    loss = loss + F.binary_cross_entropy_with_logits(dl, dy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tl += loss.item()
        P = predict(model, TR, va_t)
        ll = -np.log(np.clip(P[np.arange(len(yv)), yv], 1e-9, 1)).mean()
        acc = (P.argmax(1) == yv).mean()
        if ll < best:
            best = ll
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        print(f'fold {k} ep {ep:2d} train {tl / math.ceil(len(perm) / args.bs):.4f} val_ll {ll:.4f} acc {acc:.4f} lam {lam:.3f} {time.time() - t0:.0f}s', flush=True)
    model.load_state_dict(best_state)
    return model, best


def main():
    folds = [int(f) for f in args.folds.split(',')]
    skf = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y_all)), y_all))
    oof_path = f'artifacts/oof_{args.tag}.npy'
    oof = np.load(oof_path) if os.path.exists(oof_path) else np.zeros((len(y_all), K))
    pte = np.zeros((TE[0].shape[0], K)); pun = np.zeros((UN[0].shape[0], K))
    for k in folds:
        tr_idx, va_idx = skf[k]
        model, best = run_fold(k, tr_idx, va_idx)
        oof[va_idx] = predict(model, TR, torch.from_numpy(va_idx).to(dev))
        pte += predict(model, TE, torch.arange(TE[0].shape[0], device=dev)) / len(folds)
        pun += predict(model, UN, torch.arange(UN[0].shape[0], device=dev)) / len(folds)
        np.save(oof_path, oof)
        np.save(f'artifacts/ptest_{args.tag}.npy', pte); np.save(f'artifacts/punl_{args.tag}.npy', pun)
        print(f'fold {k} best val_ll {best:.4f}', flush=True)


if __name__ == '__main__':
    main()
