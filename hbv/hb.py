"""Round 4 (PREREG_PILOT v4.0): in-sensor yardstick with a hidden 10 m band.

Self-contained (numpy, scipy, torch, h5py only) so that it runs on any CPU or GPU host.

  python hb.py pack   <patch_dir> <sen2neon_dir> <sen2venus_dir> <out.h5>     # compact data (g10 + masks)
  python hb.py train  <data.h5> <run_dir> --hide B08 --seed 0 [--iters 100000]
  python hb.py eval   <data.h5> <run_dir>/last.pt <out.csv> --hide B08

The hidden band h is treated as a "20 m band": h20 = D(g10_h) with a 20 m-band MTF (0.29). The network is trained
with Wald pairs (40 -> 20 m) exactly as in P1, then applied at 20 -> 10 m where the true 10 m h is known.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

GUIDES = ["B02", "B03", "B04", "B08"]
MTF_G, MTF_H = 0.24, 0.29                  # 10 m bands; 20 m red-edge/NIR bands (ESA DQR 2022, as in P1)
SCL_INVALID = (0, 1, 3, 8, 9, 10, 11)
SCALE = 10000.0
HP_SIGMA_PX = 2.0                          # 20 m at 10 m grid (P1 HP-corr)
BORDER = 4


# ---------------------------------------------------------------- degradation (copied from s2sr.degrade)
def sigma_from_mtf(m: float, ratio: int = 2) -> float:
    return ratio / math.pi * math.sqrt(-2.0 * math.log(m))


def gaussian_taps(sigma: float, ratio: int = 2) -> torch.Tensor:
    half = max(ratio, math.ceil(3.0 * sigma + ratio / 2))
    pos = torch.arange(-half, half + ratio - 1 + 1, dtype=torch.float64) - (ratio - 1) / 2.0
    t = torch.exp(-0.5 * (pos / sigma) ** 2)
    return (t / t.sum()).float()


def degrade(x: torch.Tensor, sigmas, ratio: int = 2) -> torch.Tensor:
    out = []
    for b, s in enumerate(sigmas):
        k = gaussian_taps(s, ratio).to(x.device, x.dtype)
        kl = k.numel()
        lo = (kl - ratio) // 2
        hi = kl - ratio - lo
        xb = F.pad(x[:, b:b + 1], (lo, hi, lo, hi), mode="reflect")
        xb = F.conv2d(xb, k.view(1, 1, 1, -1), stride=(1, ratio))
        xb = F.conv2d(xb, k.view(1, 1, -1, 1), stride=(ratio, 1))
        out.append(xb)
    return torch.cat(out, 1)


def degrade_lanaras(x: torch.Tensor, ratio: int = 2) -> torch.Tensor:
    """PREREG v15 V4: DSen2's own degradation (Lanaras 2018, patches.downPixelAggr): Gaussian sigma = 1/ratio px
    (scipy gaussian_filter, truncate 4, 'reflect' = half-sample symmetric) then ratio x ratio mean."""
    s = 1.0 / ratio
    r = int(4.0 * s + 0.5)
    t = torch.arange(-r, r + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / s) ** 2)
    k = (k / k.sum()).to(x.device, x.dtype)
    c = x.shape[1]
    y = F.pad(x, (r, r, r, r), mode="replicate") if min(x.shape[-2:]) <= r else _sym_pad(x, r)
    y = F.conv2d(y, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.conv2d(y, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return F.avg_pool2d(y, ratio)


def _sym_pad(x, r):
    """Half-sample symmetric padding (numpy 'symmetric' / scipy 'reflect')."""
    x = torch.cat([x[..., :r, :].flip(-2), x, x[..., -r:, :].flip(-2)], -2)
    return torch.cat([x[..., :r].flip(-1), x, x[..., -r:].flip(-1)], -1)


def D_h(x, degr=None, sigma=None):
    """Degradation of the hidden / 20 m band (MTF 0.29 Gaussian, or Lanaras for PREREG v15 V4)."""
    return degrade_lanaras(x) if degr == "lanaras" else degrade(x, [sigma or SH] * x.shape[1])


def D_g(x, degr=None):
    """Degradation of the 10 m guides (MTF 0.24 Gaussian, or Lanaras)."""
    return degrade_lanaras(x) if degr == "lanaras" else degrade(x, [SG] * x.shape[1])


def upsample(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)


SG, SH = sigma_from_mtf(MTF_G), sigma_from_mtf(MTF_H)


def split_bands(hide: str, drop=None):
    """drop: band name excluded from the guides (PREREG v13 C: proxy kept out of the input, as B08 in v8)."""
    h = GUIDES.index(hide)
    d = GUIDES.index(drop) if drop else -1
    return h, [j for j in range(4) if j != h and j != d]


# ---------------------------------------------------------------- pack
def _fill(g10: np.ndarray, v10: np.ndarray) -> np.ndarray:
    if v10.all() or not v10.any():
        return g10
    idx = ndimage.distance_transform_edt(~v10, return_distances=False, return_indices=True)
    return g10[:, idx[0], idx[1]]


def pack(patch_dir: Path, neon: Path, venus: Path, out: Path):
    with h5py.File(out, "w") as o:
        for split in ("train", "val", "test", "test_ood"):
            with h5py.File(patch_dir / f"{split}.h5", "r") as f:
                n = f["g10"].shape[0]
                o.create_dataset(f"{split}/g10", data=f["g10"][:], chunks=(1, 4, 256, 256), compression="lzf")
                o.create_dataset(f"{split}/scl", data=f["scl"][:], chunks=(1, 128, 128), compression="lzf")
                units = []
                for i in range(n):
                    m = json.loads(f["meta"][i])
                    units.append(f"{m.get('region', 'na')}:{m.get('block', 'na')}")
                o.create_dataset(f"{split}/unit", data=np.array(units, dtype="S64"))
                print(split, n, flush=True)
        for name, root in (("sen2neon", neon), ("sen2venus", venus)):
            import csv
            rows = [r for r in csv.DictReader(open(root / "tiles.csv")) if r["status"] == "ok"]
            gs, vs, us, ks = [], [], [], []
            for r in rows:
                z = np.load(root / f"{r['key']}.npz")
                gs.append(np.clip(np.round(z["guide"] * SCALE), 0, 65535).astype(np.uint16))
                vs.append(z["valid"].astype(bool))
                us.append(r["unit"])
                ks.append(r["key"])
            o.create_dataset(f"{name}/g10", data=np.stack(gs), chunks=(1,) + gs[0].shape, compression="lzf")
            o.create_dataset(f"{name}/valid10", data=np.stack(vs), compression="lzf")
            o.create_dataset(f"{name}/unit", data=np.array(us, dtype="S64"))
            o.create_dataset(f"{name}/key", data=np.array(ks, dtype="S64"))
            print(name, len(rows), flush=True)


def pack_b20(patch_dir: Path, neon: Path, venus: Path, out: Path, band=3):
    """PREREG v8: the real 20 m band (x20[:, band], default B8A) for every tile of hb_data.h5, in the same order."""
    import csv
    with h5py.File(out, "w") as o:
        for split in ("train", "val", "test", "test_ood"):
            with h5py.File(patch_dir / f"{split}.h5", "r") as f:
                o.create_dataset(f"{split}/b20", data=f["x20"][:, band], chunks=(1, 128, 128), compression="lzf")
        for name, root in (("sen2neon", neon), ("sen2venus", venus)):
            rows = [r for r in csv.DictReader(open(root / "tiles.csv")) if r["status"] == "ok"]
            bs = [np.clip(np.round(np.load(root / f"{r['key']}.npz")["lr"][band] * SCALE), 0, 65535).astype(np.uint16)
                  for r in rows]
            o.create_dataset(f"{name}/b20", data=np.stack(bs), compression="lzf")
            print(name, len(rows), flush=True)


# ---------------------------------------------------------------- data (filled once, then kept on the GPU)
def prep_train_b20(b20_file, cache: Path):
    """Real 20 m band of the training patches, nearest-valid filled at 20 m, replicated 2x2 onto the 10 m grid
    so that it rotates/flips together with the guides (a 2x2-replicated image maps blocks onto blocks)."""
    bfile = cache / "train_b20_filled.npy"
    if bfile.exists():
        return bfile
    cache.mkdir(parents=True, exist_ok=True)
    v20 = np.load(cache / "train_v20.npy")
    with h5py.File(b20_file, "r") as f:
        b = f["train/b20"][:]
    out = np.empty_like(b)
    for i in range(len(b)):
        out[i] = _fill(b[i][None], v20[i])[0]
    tmp = cache / f"tmp_b_{time.time_ns()}.npy"
    np.save(tmp, out)
    Path(tmp).replace(bfile)
    return bfile


def prep_train(data, cache: Path):
    """Nearest-valid fill of the training patches, done once (same rule as P1 fill_invalid); cached as .npy."""
    gfile, vfile = cache / "train_g10_filled.npy", cache / "train_v20.npy"
    if gfile.exists() and vfile.exists():
        return gfile, vfile
    cache.mkdir(parents=True, exist_ok=True)
    with h5py.File(data, "r") as f:
        g_all, scl = f["train/g10"][:], f["train/scl"][:]
    v20 = ~np.isin(scl, SCL_INVALID)
    out = np.empty_like(g_all)
    for i in range(len(g_all)):
        v10 = np.repeat(np.repeat(v20[i], 2, 0), 2, 1)
        out[i] = _fill(g_all[i], v10)
    tmp = cache / f"tmp_{time.time_ns()}"
    np.save(f"{tmp}_g.npy", out), np.save(f"{tmp}_v.npy", v20)
    Path(f"{tmp}_g.npy").replace(gfile), Path(f"{tmp}_v.npy").replace(vfile)   # atomic for parallel seeds
    return gfile, vfile


def gpu_batch(G, V, idx, h, o, gen, augment=True, degr=None):
    """Wald pairs for the hidden band, built on the GPU. G: (N,4,256,256) fp16 reflectance; V: (N,128,128) bool."""
    g = G[idx].float()
    v = V[idx]
    if augment:                      # per-sample random 90-degree rotation and horizontal flip (as P1 _augment)
        ks = torch.randint(0, 4, (len(idx),), generator=gen, device=g.device)
        fl = torch.randint(0, 2, (len(idx),), generator=gen, device=g.device)
        gs, vs = [], []
        for j in range(len(idx)):
            gj, vj = torch.rot90(g[j], int(ks[j]), (-2, -1)), torch.rot90(v[j], int(ks[j]), (-2, -1))
            if fl[j]:
                gj, vj = torch.flip(gj, (-1,)), torch.flip(vj, (-1,))
            gs.append(gj), vs.append(vj)
        g, v = torch.stack(gs), torch.stack(vs)
    with torch.no_grad():
        if g.shape[1] == 5:                            # PREREG v8: real 20 m band stored (2x2 replicated) as channel 4
            h20 = g[:, 4:5, ::2, ::2].contiguous()
        else:
            h20 = D_h(g[:, [h]], degr)                 # (B,1,128,128) synthetic "20 m band"
        lr = D_h(h20, degr)                            # (B,1,64,64)
        guide = D_g(g[:, o], degr)                     # (B,n_guide,128,128)
    return lr, guide, h20, v


# ---------------------------------------------------------------- model (DSen2, Lanaras et al. 2018)
class ResBlock(nn.Module):
    def __init__(self, nf, scale=0.1):
        super().__init__()
        self.c1, self.c2, self.s = nn.Conv2d(nf, nf, 3, padding=1), nn.Conv2d(nf, nf, 3, padding=1), scale

    def forward(self, x):
        return x + self.s * self.c2(F.relu(self.c1(x)))


class DSen2(nn.Module):
    def __init__(self, n_lr=1, n_guide=3, nf=128, n_blocks=6):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(n_lr + n_guide, nf, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[ResBlock(nf) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(nf, n_lr, 3, padding=1)

    def forward(self, lr, guide):
        up = upsample(lr)
        return up + self.tail(self.body(self.head(torch.cat([guide, up], 1))))


class RCAB(nn.Module):
    """Residual channel-attention block (Zhang et al. 2018, RCAN)."""
    def __init__(self, nf, red=16):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(nf, nf, 3, padding=1))
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(nf, nf // red, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(nf // red, nf, 1), nn.Sigmoid())

    def forward(self, x):
        r = self.body(x)
        return x + r * self.ca(r)


class RG(nn.Module):
    def __init__(self, nf, n):
        super().__init__()
        self.body = nn.Sequential(*[RCAB(nf) for _ in range(n)], nn.Conv2d(nf, nf, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class RCANG(DSen2):
    """Guided RCAN-lite (PREREG v10): same input/global skip as DSen2; 64 features, 4 groups x 4 RCAB."""
    def __init__(self, n_lr=1, n_guide=3, nf=64, groups=4, blocks=4):
        super().__init__(n_lr, n_guide, nf, 0)
        self.body = nn.Sequential(*[RG(nf, blocks) for _ in range(groups)], nn.Conv2d(nf, nf, 3, padding=1))


# ---------------------------------------------------------------- train
def build(arch="dsen2", n_guide=3):
    """dsen2: 128 features x 6 blocks (Lanaras 2018); edsr: 64 features x 16 blocks (EDSR-style, guided, no BN);
    rcan: guided RCAN-lite (PREREG v10)."""
    if arch == "rcan":
        return RCANG(n_guide=n_guide)
    return DSen2(n_guide=n_guide) if arch == "dsen2" else DSen2(n_guide=n_guide, nf=64, n_blocks=16)


def train(data, run_dir: Path, hide, seed, iters, batch=16, lr=1e-4, warmup=1000, cache=None, arch="dsen2",
          b20=None, drop=None, degr=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed), np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cache = Path(cache) if cache else run_dir.parent / "cache"
    gfile, vfile = prep_train(data, cache)
    g_np = np.load(gfile)
    if b20:                                                    # PREREG v8: real 20 m band as channel 4
        bb = np.load(prep_train_b20(b20, cache))
        g_np = np.concatenate([g_np, np.repeat(np.repeat(bb, 2, 1), 2, 2)[:, None]], 1)
        del bb
    G = torch.from_numpy((g_np.astype(np.float32) / SCALE).astype(np.float16)).to(dev)
    del g_np
    V = torch.from_numpy(np.load(vfile)).to(dev)
    h, o = split_bands(hide, drop)
    gen = torch.Generator(device=dev).manual_seed(seed)
    model = build(arch, len(o)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    start = 0
    ck = run_dir / "last.pt"
    if ck.exists():                                            # resume (cloud sessions may stop)
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"]), scaler.load_state_dict(s["scaler"])
        start = s["step"]
        gen.manual_seed(seed * 1_000_003 + start)               # fresh but reproducible stream after a resume
    log = open(run_dir / "log.txt", "a")
    step, t0, run, n = start, time.time(), 0.0, G.shape[0]
    while step < iters:
        perm = torch.randperm(n, generator=gen, device=dev)
        for b0 in range(0, n - batch + 1, batch):              # drop_last, shuffled epochs
            if step >= iters:
                break
            lr_, gd, tgt, v = gpu_batch(G, V, perm[b0:b0 + batch], h, o, gen, degr=degr)
            f = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (iters - warmup)))
            for pg in opt.param_groups:
                pg["lr"] = lr * f
            with torch.autocast(dev, enabled=dev == "cuda"):
                out = model(lr_, gd)
            m = v[:, None].float()
            loss = ((out.float() - tgt).abs() * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            step += 1
            if step % 1000 == 0 or step == iters:
                log.write(json.dumps(dict(step=step, l1=run / 1000, sec=round(time.time() - t0, 1))) + "\n")
                log.flush()
                run = 0.0
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                                step=step, hide=hide, seed=seed, arch=arch, real20=bool(b20), drop=drop, degr=degr), ck)
            if step in (20_000,):                              # exploratory early read of H-A (PREREG v4.1)
                torch.save(dict(model=model.state_dict(), step=step), run_dir / f"step{step}.pt")
    (run_dir / "DONE").write_text(str(step))


# ---------------------------------------------------------------- eval helpers
def _smooth(img, valid, s=HP_SIGMA_PX):
    num = ndimage.gaussian_filter(np.where(valid, img, 0.0), s)
    den = ndimage.gaussian_filter(valid.astype(np.float64), s)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def _hp(z, valid):
    z = np.asarray(z, np.float64)
    return z - _smooth(z, valid)


def _stat_mask(valid, s=HP_SIGMA_PX, border=BORDER):
    m = ndimage.binary_erosion(valid, np.ones((3, 3), bool), iterations=int(math.ceil(4 * s)), border_value=0)
    m[:border], m[-border:], m[:, :border], m[:, -border:] = False, False, False, False
    return m


def _erode(valid, k):
    m = ndimage.binary_erosion(valid, np.ones((3, 3), bool), iterations=k, border_value=0)
    m[:k], m[-k:], m[:, :k], m[:, -k:] = False, False, False, False
    return m


def _mcorr(y, Z):
    X = np.column_stack([np.ones(len(y)), Z])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    vy = ((y - y.mean()) ** 2).sum()
    return float("nan") if vy <= 1e-20 else float(np.sqrt(max(0.0, 1 - (res ** 2).sum() / vy)))


def _detail(z: torch.Tensor, sig):          # z (C,H,W) -> z - U(D(z))
    return (z[None] - upsample(degrade(z[None], sig)))[0].double().numpy()


@torch.no_grad()
def evaluate(data, ckpt, out_csv, hide, splits=("test", "test_ood", "sen2neon", "sen2venus"), features=True):
    """ckpt=None: reference-free features only (seed independent). features=False: per-model statistics only."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    if ckpt is not None:
        s = torch.load(ckpt, map_location=dev)
        model = build(s.get("arch", "dsen2")).to(dev).eval()
        model.load_state_dict(s["model"])
    h, o = split_bands(hide)
    rows = []
    with h5py.File(data, "r") as f:
        for split in splits:
            g_all = f[f"{split}/g10"]
            units = [u.decode() for u in f[f"{split}/unit"][:]]
            keys = [k.decode() for k in f[f"{split}/key"][:]] if f"{split}/key" in f else [str(i) for i in range(len(units))]
            for i in range(g_all.shape[0]):
                g10 = g_all[i].astype(np.float32) / SCALE
                if f"{split}/scl" in f:
                    v20 = ~np.isin(f[f"{split}/scl"][i], SCL_INVALID)
                    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
                else:
                    v10 = f[f"{split}/valid10"][i].astype(bool)
                    v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
                g10 = _fill(g10, v10)
                g = torch.from_numpy(np.ascontiguousarray(g10))
                h10 = g[[h]]
                h20 = degrade(h10[None], [SH])[0]
                go = g[o]
                m = _stat_mask(v10)
                if m.sum() < 64:
                    continue
                row = dict(split=split, unit=units[i], key=keys[i])
                if model is not None:
                    pred = model(h20[None].to(dev), go[None].to(dev)).float()[0].cpu()
                    u = upsample(h20[None])[0]
                    R = (pred - u)[0].double().numpy()
                    U = u[0].double().numpy()
                    T = h10[0].double().numpy()
                    hu, hr, hf = _hp(U, v10)[m], _hp(R, v10)[m], _hp(T, v10)[m]
                    row.update(n=int(m.sum()), su=hu.sum(), sr=hr.sum(), sf=hf.sum(), suu=(hu * hu).sum(),
                               srr=(hr * hr).sum(), sff=(hf * hf).sum(), sur=(hu * hr).sum(), suf=(hu * hf).sum(),
                               srf=(hr * hf).sum(), sd_r=float(R[_erode(v10, 4)].std()))
                # ---- reference-free features (only S2 inputs: h20 and the three other 10 m bands)
                m10, m20 = _erode(v10, 8), _erode(v20, 4)
                if features and m10.sum() >= 500 and m20.sum() >= 500:
                    gc = degrade(go[None], [SG] * 3)[0]                          # others at 20 m
                    Gn = _detail(go, [SG] * 3)[:, m10].T                         # native octave, 10 m
                    Gt = _detail(gc, [SG] * 3)[:, m20].T                         # training octave, 20 m
                    Ht = _detail(h20, [SH])[0][m20]
                    cn = [_mcorr(Gn[:, j], np.delete(Gn, j, 1)) for j in range(3)]
                    ct = [_mcorr(Gt[:, j], np.delete(Gt, j, 1)) for j in range(3)]
                    dgn = _detail(go, [SG] * 3)[:, _erode(v10, 4)].std(1)
                    vc = _erode(v20, 2)
                    dgt = _detail(gc, [SG] * 3)[:, vc].std(1)
                    row.update(cbt=_mcorr(Ht, Gt), rho=float(np.median(dgn / dgt)),
                               d_target=float(_detail(h20, [SH])[0][vc].std()),
                               **{f"cn{j}": cn[j] for j in range(3)}, **{f"ct{j}": ct[j] for j in range(3)})
                rows.append(row)
    import csv
    with open(out_csv, "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "unit", "key"), k))
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(out_csv, len(rows))


def _suff(U, R, T, valid, m, s=HP_SIGMA_PX, prefix=""):
    """Sufficient statistics of HP-corr(U + a R, T) for any a (same as evaluate)."""
    hu, hr, hf = _hp_s(U, valid, s)[m], _hp_s(R, valid, s)[m], _hp_s(T, valid, s)[m]
    p = prefix
    return {f"{p}n": int(m.sum()), f"{p}su": hu.sum(), f"{p}sr": hr.sum(), f"{p}sf": hf.sum(), f"{p}suu": (hu * hu).sum(),
            f"{p}srr": (hr * hr).sum(), f"{p}sff": (hf * hf).sum(), f"{p}sur": (hu * hr).sum(),
            f"{p}suf": (hu * hf).sum(), f"{p}srf": (hr * hf).sum()}


def _hp_s(z, valid, s):
    z = np.asarray(z, np.float64)
    return z - _smooth(z, valid, s)


@torch.no_grad()
def evaluate_real20(data, b20_file, ckpt, out_csv, hide="B08", splits=("test", "test_ood", "sen2neon")):
    """PREREG v8. N-P: native 20->10 m vs the real 10 m proxy band (hide); W-T: Wald 40->20 m vs the real 20 m band;
    W-P: the same Wald output vs D(proxy) at 20 m. Also the Wald-octave detail correlation real-vs-proxy."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.load(ckpt, map_location=dev)
    model = build(s.get("arch", "dsen2")).to(dev).eval()
    model.load_state_dict(s["model"])
    h, o = split_bands(hide)
    rows = []
    with h5py.File(data, "r") as f, h5py.File(b20_file, "r") as fb:
        for split in splits:
            g_all, b_all = f[f"{split}/g10"], fb[f"{split}/b20"]
            units = [u.decode() for u in f[f"{split}/unit"][:]]
            keys = [k.decode() for k in f[f"{split}/key"][:]] if f"{split}/key" in f else [str(i) for i in range(len(units))]
            for i in range(g_all.shape[0]):
                g10 = g_all[i].astype(np.float32) / SCALE
                if f"{split}/scl" in f:
                    v20 = ~np.isin(f[f"{split}/scl"][i], SCL_INVALID)
                    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
                else:
                    v10 = f[f"{split}/valid10"][i].astype(bool)
                    v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
                m, m20 = _stat_mask(v10), _stat_mask(v20)
                if m.sum() < 64 or m20.sum() < 64:
                    continue
                g10 = _fill(g10, v10)
                b20 = _fill(b_all[i].astype(np.float32)[None] / SCALE, v20)
                g = torch.from_numpy(np.ascontiguousarray(g10))
                h20 = torch.from_numpy(np.ascontiguousarray(b20))           # real 20 m band (1,H,W)
                go = g[o]
                row = dict(split=split, unit=units[i], key=keys[i])
                # native, proxy reference
                pred = model(h20[None].to(dev), go[None].to(dev)).float()[0].cpu()
                u = upsample(h20[None])[0]
                R = (pred - u)[0].double().numpy()
                row.update(_suff(u[0].double().numpy(), R, g[h].double().numpy(), v10, m), sd_r=float(R[_erode(v10, 4)].std()))
                # Wald octave
                lr40 = degrade(h20[None], [SH])
                gd = degrade(go[None], [SG] * 3)
                p20 = model(lr40.to(dev), gd.to(dev)).float()[0].cpu()
                u20 = upsample(lr40)[0]
                R20 = (p20 - u20)[0].double().numpy()
                U20 = u20[0].double().numpy()
                prox20 = degrade(g[[h]][None], [SH])[0, 0].double().numpy()
                row.update(_suff(U20, R20, h20[0].double().numpy(), v20, m20, prefix="wt_"))
                row.update(_suff(U20, R20, prox20, v20, m20, prefix="wp_"))
                dt = _detail(h20, [SH])[0][m20]
                dp = _detail(torch.from_numpy(prox20[None]).float(), [SH])[0][m20]
                row["c_proxy_wald"] = float(np.corrcoef(dt, dp)[0, 1])
                rows.append(row)
    import csv
    with open(out_csv, "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "unit", "key"), k))
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(out_csv, len(rows))


@torch.no_grad()
def evaluate_octaves(data, ckpt, out_csv, proxy=None, splits=("test", "test_ood", "sen2neon"), mtf_h=None, shift10=0):
    """PREREG v13. Statistics at both octaves for a hidden-band network (h20 = D(true 10 m band)).
    N-T: native 20->10 m vs the true hidden band (no prefix). W-T (wt_): Wald 40->20 m vs h20.
    With proxy (a 10 m band name kept out of the guides): N-P (np_) vs the proxy at 10 m, W-P (wp_) vs D(proxy).
    mtf_h / shift10 (v13 D): build h20 with another MTF, or after rolling the 10 m band by shift10 px (rows and cols);
    the truth for N-T stays the unshifted band, i.e. a co-registration error between input and truth."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.load(ckpt, map_location=dev)
    hide, drop, degr = s["hide"], s.get("drop"), s.get("degr")
    h, o = split_bands(hide, drop)
    model = build(s.get("arch", "dsen2"), len(o)).to(dev).eval()
    model.load_state_dict(s["model"])
    sh = sigma_from_mtf(mtf_h) if mtf_h else SH
    p = GUIDES.index(proxy) if proxy else None
    assert p is None or p not in o, "proxy must not be a guide"
    rows = []
    with h5py.File(data, "r") as f:
        for split in splits:
            g_all = f[f"{split}/g10"]
            units = [u.decode() for u in f[f"{split}/unit"][:]]
            keys = [k.decode() for k in f[f"{split}/key"][:]] if f"{split}/key" in f else [str(i) for i in range(len(units))]
            for i in range(g_all.shape[0]):
                g10 = g_all[i].astype(np.float32) / SCALE
                if f"{split}/scl" in f:
                    v20 = ~np.isin(f[f"{split}/scl"][i], SCL_INVALID)
                    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
                else:
                    v10 = f[f"{split}/valid10"][i].astype(bool)
                    v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
                m, m20 = _stat_mask(v10), _stat_mask(v20)
                if m.sum() < 64 or m20.sum() < 64:
                    continue
                g = torch.from_numpy(np.ascontiguousarray(_fill(g10, v10)))
                hb10 = g[[h]]
                if shift10:
                    hb10 = torch.roll(hb10, (shift10, shift10), (-2, -1))
                h20 = D_h(hb10[None], degr, sh)                           # (1,1,128,128)
                go = g[o][None]
                row = dict(split=split, unit=units[i], key=keys[i])
                pred = model(h20.to(dev), go.to(dev)).float().cpu()
                u = upsample(h20)
                U, R = u[0, 0].double().numpy(), (pred - u)[0, 0].double().numpy()
                row.update(_suff(U, R, g[h].double().numpy(), v10, m), sd_r=float(R[_erode(v10, 4)].std()))
                lr40 = D_h(h20, degr)
                gd = D_g(go, degr)
                p20 = model(lr40.to(dev), gd.to(dev)).float().cpu()
                u20 = upsample(lr40)
                U20, R20 = u20[0, 0].double().numpy(), (p20 - u20)[0, 0].double().numpy()
                row.update(_suff(U20, R20, h20[0, 0].double().numpy(), v20, m20, prefix="wt_"))
                if p is not None:
                    row.update(_suff(U, R, g[p].double().numpy(), v10, m, prefix="np_"))
                    prox20 = D_h(g[[p]][None], degr)[0, 0].double().numpy()
                    row.update(_suff(U20, R20, prox20, v20, m20, prefix="wp_"))
                rows.append(row)
    import csv
    with open(out_csv, "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "unit", "key"), k))
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(out_csv, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--hide", default="B08")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--cache")
    ap.add_argument("--arch", default="dsen2")
    ap.add_argument("--splits", default="test,test_ood,sen2neon,sen2venus")
    ap.add_argument("--b20", help="PREREG v8: HDF5 with the real 20 m band (pack_b20); hide = proxy band")
    ap.add_argument("--drop", help="PREREG v13 C: guide band left out of the input (kept as proxy)")
    ap.add_argument("--proxy", help="PREREG v13 C: proxy band for eval_oct")
    ap.add_argument("--mtf", type=float, help="PREREG v13 D: MTF used to build h20 at eval")
    ap.add_argument("--shift", type=int, default=0, help="PREREG v13 D: roll of the 10 m band (px) before D")
    ap.add_argument("--degr", help="PREREG v15 V4: 'lanaras' = DSen2's own degradation for training")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(*map(Path, a.args))
    elif a.cmd == "pack_b20":
        pack_b20(*map(Path, a.args))
    elif a.cmd == "eval_real20":                # hb.py eval_real20 <data.h5> <ckpt> <out.csv> --b20 b20.h5
        evaluate_real20(a.args[0], a.b20, a.args[1], a.args[2], a.hide, tuple(a.splits.split(","))[:3])
    elif a.cmd == "train":
        train(a.args[0], Path(a.args[1]), a.hide, a.seed, a.iters, cache=a.cache, arch=a.arch, b20=a.b20, drop=a.drop, degr=a.degr)
    elif a.cmd == "eval_oct":                   # hb.py eval_oct <data.h5> <ckpt> <out.csv> [--proxy B03] [--mtf] [--shift]
        evaluate_octaves(a.args[0], a.args[1], a.args[2], a.proxy, tuple(a.splits.split(","))[:3], a.mtf, a.shift)
    elif a.cmd == "eval":                       # per-model statistics
        evaluate(a.args[0], a.args[1], a.args[2], a.hide, tuple(a.splits.split(",")), features=False)
    elif a.cmd == "features":                   # reference-free features, once:  hb.py features <data.h5> <out.csv>
        evaluate(a.args[0], None, a.args[1], a.hide, tuple(a.splits.split(",")), features=True)
