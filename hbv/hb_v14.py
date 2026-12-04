"""PREREG_PILOT v14: the public pretrained DSen2 (Lanaras et al. 2018, s2_032_lr_1e-04.hdf5) through the v8 proxy check.

  python3 -I hb_v14.py check  <weights.hdf5> <data_cache>          # PyTorch port vs an independent NumPy reference
  python3 -I hb_v14.py eval   <weights.hdf5> <data_cache> <out.csv> [splits...]

Port: input = concat(B2,B3,B4,B8 at 10 m, B5,B6,B7,B8A,B11,B12 upsampled to 10 m) / 2000; conv3x3+relu (10->128);
6 residual blocks (conv-relu-conv, x0.1, skip); conv3x3 (128->6); + upsampled 20 m input. The upsampling is the one
of the original code (skimage resize, order 1, i.e. bilinear on pixel centres), so U = bilinear here.
Whole tile inference with reflect padding (16 px at 10 m) instead of the original 128 px patches with an 8 px border.
Output channel 3 = B8A. Statistics as hb.evaluate_real20: N-P (np_) vs real B08 at 10 m, W-T (wt_) vs real B8A at
20 m, W-P (wp_) vs D(B08) at 20 m. Wald inputs: 10 m bands degraded with MTF 0.24, 20 m bands with MTF 0.29 (HBV).
Also N-T-free descriptives: Wald HP-RMSE of the network vs bilinear on B8A (sanity: the port must beat bilinear).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hb import SCALE, SCL_INVALID, SG, SH, _erode, _fill, _stat_mask, _suff, degrade  # noqa: E402

DS = 2000.0          # DSen2 input scale on DN (= reflectance * 1e4)
PAD = 16             # at 10 m
B8A, B08 = 3, 3      # index in the 20 m stack / in the 10 m stack


class DSen2Pub(nn.Module):
    def __init__(self, nres=6, f=128):
        super().__init__()
        self.head = nn.Conv2d(10, f, 3, padding=1)
        self.body = nn.ModuleList([nn.ModuleList([nn.Conv2d(f, f, 3, padding=1), nn.Conv2d(f, f, 3, padding=1)])
                                   for _ in range(nres)])
        self.tail = nn.Conv2d(f, 6, 3, padding=1)

    def forward(self, x10, x20u):
        x = F.relu(self.head(torch.cat([x10, x20u], 1)))
        for c1, c2 in self.body:
            x = x + 0.1 * c2(F.relu(c1(x)))
        return self.tail(x) + x20u


def keras_weights(path):
    with h5py.File(path, "r") as f:
        g = f["model_weights"]
        return [(g[f"conv2d_{i}/conv2d_{i}/kernel:0"][:], g[f"conv2d_{i}/conv2d_{i}/bias:0"][:]) for i in range(1, 15)]


def load(path):
    w = keras_weights(path)
    m = DSen2Pub()
    convs = [m.head] + [c for blk in m.body for c in blk] + [m.tail]
    assert len(convs) == len(w) == 14
    with torch.no_grad():
        for c, (k, b) in zip(convs, w):
            c.weight.copy_(torch.from_numpy(k).permute(3, 2, 0, 1))      # (kh,kw,in,out) -> (out,in,kh,kw)
            c.bias.copy_(torch.from_numpy(b))
    return m.eval()


def up2(x):          # skimage resize order=1 for an exact x2: bilinear on pixel centres
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


@torch.no_grad()
def run(model, g10, x20):
    """g10 (1,4,H,W), x20 (1,6,H/2,W/2) in reflectance. Returns (pred, U) at 10 m, reflectance, (1,6,H,W)."""
    p = PAD
    a = F.pad(g10 * SCALE / DS, (p, p, p, p), mode="reflect")
    b = F.pad(x20 * SCALE / DS, (p // 2,) * 4, mode="reflect")
    bu = up2(b)
    y = model(a, bu)
    s = DS / SCALE
    return y[..., p:-p, p:-p] * s, bu[..., p:-p, p:-p] * s


def np_reference(w, x):
    """Independent NumPy forward pass with Keras semantics (channels_last, 'same' padding, cross-correlation)."""
    def conv(z, k, b):                                   # z (H,W,C), k (3,3,C,O)
        zp = np.pad(z, ((1, 1), (1, 1), (0, 0)))
        H, W = z.shape[:2]
        out = np.zeros((H, W, k.shape[3]), np.float64)
        for i in range(3):
            for j in range(3):
                out += zp[i:i + H, j:j + W] @ k[i, j]
        return out + b
    z = np.maximum(conv(x, *w[0]), 0)
    for r in range(6):
        t = conv(np.maximum(conv(z, *w[1 + 2 * r]), 0), *w[2 + 2 * r])
        z = z + 0.1 * t
    return conv(z, *w[13]) + x[..., 4:]


def tiles(cache: Path, split):
    """Yield (unit, key, g10 (4,256,256), x20 (6,128,128), v10, v20) in reflectance, raw (not filled)."""
    with h5py.File(cache / "hb_data.h5", "r") as f:
        units = [u.decode() for u in f[f"{split}/unit"][:]]
        if split == "sen2neon":
            keys = [k.decode() for k in f[f"{split}/key"][:]]
            for u, k in zip(units, keys):
                z = np.load(cache / "sen2neon" / f"{k}.npz")
                v10 = z["valid"].astype(bool)
                v20 = v10.reshape(128, 2, 128, 2).all(axis=(1, 3))
                yield u, k, z["guide"].astype(np.float32), z["lr"].astype(np.float32), v10, v20
            return
        with h5py.File(cache / "patches" / f"{split}.h5", "r") as p:
            assert p["g10"].shape[0] == len(units)
            assert np.array_equal(p["g10"][0], f[f"{split}/g10"][0]), "tile order differs from hb_data.h5"
            for i, u in enumerate(units):
                v20 = ~np.isin(p["scl"][i], SCL_INVALID)
                v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
                yield (u, str(i), p["g10"][i].astype(np.float32) / SCALE, p["x20"][i].astype(np.float32) / SCALE,
                       v10, v20)


@torch.no_grad()
def check(weights, cache):
    w = [(k.astype(np.float64), b.astype(np.float64)) for k, b in keras_weights(weights)]
    m = load(weights).double()
    u, k, g10, x20, v10, v20 = next(tiles(Path(cache), "test"))
    g = torch.from_numpy(g10[:, 64:128, 64:128])[None].double() * SCALE / DS
    x = up2(torch.from_numpy(x20[:, 32:64, 32:64])[None].double() * SCALE / DS)
    yt = m(g, x)[0].permute(1, 2, 0).numpy()
    xin = torch.cat([g, x], 1)[0].permute(1, 2, 0).numpy()
    yn = np_reference(w, xin)
    err = np.abs(yt - yn).max()
    print(f"max |torch - numpy| = {err:.3e} (output range {yn.min():.3f}..{yn.max():.3f})")
    assert err < 1e-8


@torch.no_grad()
def evaluate(weights, cache, out_csv, splits=("test", "test_ood", "sen2neon")):
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "2")))
    model = load(weights)
    cache = Path(cache)
    rows = []
    for split in splits:
        for unit, key, g10, x20, v10, v20 in tiles(cache, split):
            m, m20 = _stat_mask(v10), _stat_mask(v20)
            if m.sum() < 64 or m20.sum() < 64:
                continue
            g = torch.from_numpy(np.ascontiguousarray(_fill(g10, v10)))[None]
            x = torch.from_numpy(np.ascontiguousarray(_fill(x20, v20)))[None]
            row = dict(split=split, unit=unit, key=key)
            pred, U = run(model, g, x)
            Ub, Rb = U[0, B8A].double().numpy(), (pred - U)[0, B8A].double().numpy()
            row.update(_suff(Ub, Rb, g[0, B08].double().numpy(), v10, m, prefix="np_"), sd_r=float(Rb[_erode(v10, 4)].std()))
            # Wald octave: 10 m -> 20 m (MTF 0.24), 20 m -> 40 m (MTF 0.29)
            gd = degrade(g, [SG] * 4)
            xd = degrade(x, [SH] * 6)
            p20, U20 = run(model, gd, xd)
            U2, R2 = U20[0, B8A].double().numpy(), (p20 - U20)[0, B8A].double().numpy()
            t20 = x[0, B8A].double().numpy()
            prox20 = degrade(g[:, [B08]], [SH])[0, 0].double().numpy()
            row.update(_suff(U2, R2, t20, v20, m20, prefix="wt_"))
            row.update(_suff(U2, R2, prox20, v20, m20, prefix="wp_"))
            # sanity (descriptive): Wald RMSE of the network and of bilinear on B8A and on all six bands
            e_net = (p20[0] - x[0]).double().numpy()[:, m20]
            e_bil = (U20[0] - x[0]).double().numpy()[:, m20]
            row.update(rmse_net_b8a=float(np.sqrt((e_net[B8A] ** 2).mean())), rmse_bil_b8a=float(np.sqrt((e_bil[B8A] ** 2).mean())),
                       rmse_net_all=float(np.sqrt((e_net ** 2).mean())), rmse_bil_all=float(np.sqrt((e_bil ** 2).mean())))
            rows.append(row)
        print(split, sum(r["split"] == split for r in rows), flush=True)
    with open(out_csv, "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "unit", "key"), k))
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        wr.writerows(rows)
    print(out_csv, len(rows))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check(sys.argv[2], sys.argv[3])
    elif cmd == "eval":
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4], tuple(sys.argv[5:]) or ("test", "test_ood", "sen2neon"))
