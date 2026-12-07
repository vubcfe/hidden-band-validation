"""PREREG_PILOT v15: confirmatory hold-out (val) and the pre-registered descriptive checks E1-E6.

  python hb_v15.py eval <data.h5> <ckpt> <out.csv> [splits]          # V1-V3, E2, E3, E4 for a hidden-band network
  python hb_v15.py mtf  <data.h5> <b20.h5> <out.csv> [splits]          # E1: in-sensor MTF of B8A from B08
  python hb_v15.py pubwald <weights.hdf5> <data_cache> <out.csv> [splits]   # E5: public DSen2, own degradation

Per tile (eval), with yhat(a) = U + a R on the native octave (20 -> 10 m) and T the true 10 m hidden band:
- HP sufficient statistics (hb._suff) at sigma 2 (no prefix), 1 (s1_), 3 (s3_);
- E2 truth-only shift: T moved by d px in rows and cols with a Fourier shift, d = 0.25, 0.5, 1 (sh025_, sh05_, sh1_);
- E4 full-band (raw) MSE statistics fb_*; NDVI SSE on the alpha grid (hidden B08 only; B04 real);
  per-annulus Fourier statistics (6 equal annuli of radial frequency up to 0.5 cyc/px, corners in the last);
- E3 reference-free full-resolution criteria on the alpha grid: D_s (QNR spatial distortion, Q on 32x32 blocks at
  10 m and 16x16 at 20 m, mean over guides), D_rho (1 - mean local correlation in 2x2 windows, mean over guides),
  R-Q (Q between D(yhat) and the 20 m input, 16x16 blocks).
"""
from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hb  # noqa: E402
from hb import (GUIDES, SCALE, SCL_INVALID, D_g, D_h, _fill, _stat_mask, _suff, build, split_bands,  # noqa: E402
                upsample)

AG = np.round(np.arange(0, 1.5001, 0.05), 2)
SHIFTS = {"sh025_": 0.25, "sh05_": 0.5, "sh1_": 1.0}
NANN = 6


def tiles(f, split):
    units = [u.decode() for u in f[f"{split}/unit"][:]]
    keys = [k.decode() for k in f[f"{split}/key"][:]] if f"{split}/key" in f else [str(i) for i in range(len(units))]
    g_all = f[f"{split}/g10"]
    nmax = int(os.environ.get("HB_MAXT", 0)) or g_all.shape[0]
    for i in range(min(nmax, g_all.shape[0])):
        g10 = g_all[i].astype(np.float32) / SCALE
        if f"{split}/scl" in f:
            v20 = ~np.isin(f[f"{split}/scl"][i], SCL_INVALID)
            v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
        else:
            v10 = f[f"{split}/valid10"][i].astype(bool)
            v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
        yield i, units[i], keys[i], g10, v10, v20


def fourier_shift(z: np.ndarray, d: float) -> np.ndarray:
    H, W = z.shape
    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.rfftfreq(W)[None, :]
    ph = np.exp(-2j * np.pi * (ky * d + kx * d))
    return np.fft.irfft2(np.fft.rfft2(z) * ph, s=(H, W))


def annuli(R: np.ndarray, E: np.ndarray):
    """Per-annulus sum |R_k|^2 and Re(conj(R_k) E_k) (means removed)."""
    H, W = R.shape
    fr = np.fft.rfft2(R - R.mean())
    fe = np.fft.rfft2(E - E.mean())
    rad = np.sqrt(np.fft.fftfreq(H)[:, None] ** 2 + np.fft.rfftfreq(W)[None, :] ** 2)
    b = np.minimum((rad / 0.5 * NANN).astype(int), NANN - 1)
    w = np.ones_like(rad)
    w[:, 1:-1] = 2.0                                   # rfft: interior columns stand for two coefficients
    rr = np.bincount(b.ravel(), (w * np.abs(fr) ** 2).ravel(), NANN)
    re = np.bincount(b.ravel(), (w * (np.conj(fr) * fe).real).ravel(), NANN)
    return rr, re


def q_blocks(a: torch.Tensor, b: torch.Tensor, bs: int) -> torch.Tensor:
    """Universal image quality index Q (Wang & Bovik 2002) on non-overlapping bs x bs blocks, averaged.
    a: (A,1,H,W) (A = number of alphas or 1), b: (1 or A,1,H,W). Returns (A,)."""
    ma, mb = F.avg_pool2d(a, bs), F.avg_pool2d(b, bs)
    va = F.avg_pool2d(a * a, bs) - ma ** 2
    vb = F.avg_pool2d(b * b, bs) - mb ** 2
    cab = F.avg_pool2d(a * b, bs) - ma * mb
    q = 4 * cab * ma * mb / ((va + vb) * (ma ** 2 + mb ** 2)).clamp_min(1e-20)
    return q.mean(dim=(1, 2, 3))


def local_corr(a: torch.Tensor, b: torch.Tensor, w: int = 2) -> torch.Tensor:
    """Mean local correlation coefficient in w x w sliding windows (Scarpa & Ciotola 2022, sigma = R = 2)."""
    ma, mb = F.avg_pool2d(a, w, 1), F.avg_pool2d(b, w, 1)
    va = (F.avg_pool2d(a * a, w, 1) - ma ** 2).clamp_min(0)
    vb = (F.avg_pool2d(b * b, w, 1) - mb ** 2).clamp_min(0)
    c = F.avg_pool2d(a * b, w, 1) - ma * mb
    r = c / torch.sqrt(va * vb).clamp_min(1e-12)
    ok = (va > 1e-12) & (vb > 1e-12)
    return (r * ok).sum(dim=(1, 2, 3)) / ok.sum(dim=(1, 2, 3)).clamp_min(1)


@torch.no_grad()
def evaluate(data, ckpt, out_csv, splits=("val", "test", "test_ood", "sen2neon")):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.load(ckpt, map_location=dev)
    hide, drop, degr = s["hide"], s.get("drop"), s.get("degr")
    h, o = split_bands(hide, drop)
    model = build(s.get("arch", "dsen2"), len(o)).to(dev).eval()
    model.load_state_dict(s["model"])
    ag = torch.tensor(AG, dtype=torch.float64, device=dev).view(-1, 1, 1, 1)
    b04 = GUIDES.index("B04")
    rows = []
    with h5py.File(data, "r") as f:
        for split in splits:
            for i, unit, key, g10, v10, v20 in tiles(f, split):
                m, m20 = _stat_mask(v10), _stat_mask(v20)
                if m.sum() < 64 or m20.sum() < 64:
                    continue
                g = torch.from_numpy(np.ascontiguousarray(_fill(g10, v10)))
                h20 = D_h(g[[h]][None], degr)
                go = g[o][None]
                pred = model(h20.to(dev), go.to(dev)).float().cpu()
                u = upsample(h20)
                U, R = u[0, 0].double().numpy(), (pred - u)[0, 0].double().numpy()
                T = g[h].double().numpy()
                row = dict(split=split, unit=unit, key=key)
                row.update(_suff(U, R, T, v10, m))
                for sg, p in ((1.0, "s1_"), (3.0, "s3_")):
                    row.update(_suff(U, R, T, v10, _stat_mask(v10, sg), s=sg, prefix=p))
                for p, d in SHIFTS.items():
                    row.update(_suff(U, R, fourier_shift(T, d), v10, m, prefix=p))
                e = (U - T)[m]
                r = R[m]
                row.update(fb_n=int(m.sum()), fb_ee=float((e * e).sum()), fb_er=float((e * r).sum()),
                           fb_rr=float((r * r).sum()))
                rr, re = annuli(R, T - U)
                row.update({f"an{k}_rr": rr[k] for k in range(NANN)})
                row.update({f"an{k}_re": re[k] for k in range(NANN)})
                # alpha-grid quantities on the GPU
                Ut, Rt = u.to(dev).double(), (pred - u).to(dev).double()
                Y = Ut + ag * Rt                                           # (A,1,H,W)
                if hide == "B08":
                    red = g[b04].to(dev).double()
                    tn = (g[h].to(dev).double() - red) / (g[h].to(dev).double() + red).clamp_min(1e-4)
                    yn = (Y[:, 0] - red) / (Y[:, 0] + red).clamp_min(1e-4)
                    mt = torch.from_numpy(m).to(dev)
                    sse = (((yn - tn) ** 2) * mt).sum(dim=(1, 2)).cpu().numpy()
                    row.update({f"ndvi_sse_{a:.2f}": float(v) for a, v in zip(AG, sse)})
                    row["ndvi_n"] = int(m.sum())
                x20 = h20.to(dev).double()
                gd = D_g(go, degr).to(dev).double()
                gg = go.to(dev).double()
                ds = torch.zeros(len(AG), dtype=torch.float64, device=dev)
                dr = torch.zeros_like(ds)
                for j in range(len(o)):
                    qh = q_blocks(Y, gg[:, j:j + 1], 32)
                    ql = q_blocks(x20, gd[:, j:j + 1], 16)
                    ds += (qh - ql).abs()
                    dr += 1 - local_corr(Y, gg[:, j:j + 1].expand_as(Y))
                ds, dr = ds / len(o), dr / len(o)
                rq = q_blocks(D_h(Y.float(), degr).double(), x20, 16)
                for a, v1, v2, v3 in zip(AG, ds.cpu().numpy(), dr.cpu().numpy(), rq.cpu().numpy()):
                    row[f"ds_{a:.2f}"], row[f"drho_{a:.2f}"], row[f"rq_{a:.2f}"] = float(v1), float(v2), float(v3)
                rows.append(row)
            print(split, sum(r["split"] == split for r in rows), flush=True)
    write(rows, out_csv)


def write(rows, out_csv):
    with open(out_csv, "w", newline="") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("split", "unit", "key"), k))
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    print(out_csv, len(rows))


def mtf_fit(data, b20_file, out_csv, splits=("val", "test", "test_ood", "sen2neon")):
    """E1. For each tile: MTF m (Nyquist, grid 0.10-0.50) minimising the residual of a linear fit of the detail of
    D_m(B08) on the detail of the real B8A at 20 m (detail = z - smooth_sigma2(z), valid-weighted)."""
    grid = np.round(np.arange(0.10, 0.5001, 0.01), 2)
    b08 = GUIDES.index("B08")
    rows = []
    with h5py.File(data, "r") as f, h5py.File(b20_file, "r") as fb:
        for split in splits:
            b_all = fb[f"{split}/b20"]
            for i, unit, key, g10, v10, v20 in tiles(f, split):
                m20 = _stat_mask(v20)
                if m20.sum() < 256:
                    continue
                g = torch.from_numpy(np.ascontiguousarray(_fill(g10, v10)))[[b08]][None].double()
                y = _fill(b_all[i].astype(np.float32)[None] / SCALE, v20)[0].astype(np.float64)
                hy = hb._hp_s(y, v20, 2.0)[m20]
                res = []
                for mt in grid:
                    x = hb.degrade(g, [hb.sigma_from_mtf(mt)])[0, 0].numpy()
                    hx = hb._hp_s(x, v20, 2.0)[m20]
                    X = np.column_stack([np.ones_like(hx), hx])
                    beta, *_ = np.linalg.lstsq(X, hy, rcond=None)
                    res.append(float(((hy - X @ beta) ** 2).mean() / max(hy.var(), 1e-20)))
                k = int(np.argmin(res))
                rows.append(dict(split=split, unit=unit, key=key, mtf_hat=float(grid[k]), rel_res=res[k],
                                 edge=int(k in (0, len(grid) - 1))))
            print(split, sum(r["split"] == split for r in rows), flush=True)
    write(rows, out_csv)


@torch.no_grad()
def pub_wald(weights, cache, out_csv, splits=("test", "test_ood", "sen2neon")):
    """E5. Public DSen2 at the Wald octave with its own degradation (downPixelAggr) instead of the HBV MTFs."""
    import hb_v14 as v
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = v.load(weights).to(dev)
    rows = []
    for split in splits:
        for unit, key, g10, x20, v10, v20 in v.tiles(Path(cache), split):
            m20 = _stat_mask(v20)
            if m20.sum() < 64:
                continue
            g = torch.from_numpy(np.ascontiguousarray(_fill(g10, v10)))[None]
            x = torch.from_numpy(np.ascontiguousarray(_fill(x20, v20)))[None]
            gd, xd = hb.degrade_lanaras(g), hb.degrade_lanaras(x)
            p20, U20 = v.run(model, gd.to(dev), xd.to(dev))
            p20, U20 = p20.cpu(), U20.cpu()
            U2, R2 = U20[0, v.B8A].double().numpy(), (p20 - U20)[0, v.B8A].double().numpy()
            row = dict(split=split, unit=unit, key=key)
            row.update(_suff(U2, R2, x[0, v.B8A].double().numpy(), v20, m20, prefix="wt_"))
            e_net = (p20[0] - x[0]).double().numpy()[:, m20]
            e_bil = (U20[0] - x[0]).double().numpy()[:, m20]
            row.update(rmse_net_b8a=float(np.sqrt((e_net[v.B8A] ** 2).mean())),
                       rmse_bil_b8a=float(np.sqrt((e_bil[v.B8A] ** 2).mean())))
            rows.append(row)
        print(split, sum(r["split"] == split for r in rows), flush=True)
    write(rows, out_csv)


@torch.no_grad()
def ndvi_robust(data, ckpt, out_csv, splits=("val", "test", "test_ood", "sen2neon"), floor=0.10):
    """v15 E4 deviation: NDVI error only where true B4 + B8 >= floor; SSE and SAE on the alpha grid."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.load(ckpt, map_location=dev)
    hide, drop, degr = s["hide"], s.get("drop"), s.get("degr")
    assert hide == "B08"
    h, o = split_bands(hide, drop)
    model = build(s.get("arch", "dsen2"), len(o)).to(dev).eval()
    model.load_state_dict(s["model"])
    ag = torch.tensor(AG, dtype=torch.float64, device=dev).view(-1, 1, 1)
    b04 = GUIDES.index("B04")
    rows = []
    with h5py.File(data, "r") as f:
        for split in splits:
            for i, unit, key, g10, v10, v20 in tiles(f, split):
                m = _stat_mask(v10)
                if m.sum() < 64:
                    continue
                g = torch.from_numpy(np.ascontiguousarray(_fill(g10, v10)))
                h20 = D_h(g[[h]][None], degr)
                pred = model(h20.to(dev), g[o][None].to(dev)).double()
                u = upsample(h20).to(dev).double()
                Y = (u + ag.unsqueeze(1) * (pred - u))[:, 0]
                red, nir = g[b04].to(dev).double(), g[h].to(dev).double()
                mt = torch.from_numpy(m).to(dev) & ((red + nir) >= floor)
                row = dict(split=split, unit=unit, key=key, ndvr_n=int(mt.sum()))
                if mt.sum() > 0:
                    tn = (nir - red) / (nir + red)
                    yn = (Y - red) / (Y + red).clamp_min(1e-4)
                    err = (yn - tn) * mt
                    row.update({f"ndvr_sse_{a:.2f}": float(v) for a, v in zip(AG, (err ** 2).sum(dim=(1, 2)).cpu().numpy())})
                    row.update({f"ndvr_sae_{a:.2f}": float(v) for a, v in zip(AG, err.abs().sum(dim=(1, 2)).cpu().numpy())})
                rows.append(row)
            print(split, sum(r["split"] == split for r in rows), flush=True)
    write(rows, out_csv)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "eval":
        evaluate(args[0], args[1], args[2], tuple(args[3].split(",")) if len(args) > 3 else ("val", "test", "test_ood", "sen2neon"))
    elif cmd == "mtf":
        mtf_fit(args[0], args[1], args[2], tuple(args[3].split(",")) if len(args) > 3 else ("val", "test", "test_ood", "sen2neon"))
    elif cmd == "ndvi":
        ndvi_robust(args[0], args[1], args[2])
    elif cmd == "pubwald":
        pub_wald(args[0], args[1], args[2], tuple(args[3].split(",")) if len(args) > 3 else ("test", "test_ood", "sen2neon"))
