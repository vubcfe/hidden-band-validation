"""Per-tile cross-band detail coherence features (PREREG_PILOT.md v1.0, idea A).

  PYTHONPATH=<s2sr_bench>/src python3 -I coh_features.py <sen2neon_dir> <mtf.yaml> <out.csv>

Only Sentinel-2 inputs are used for kappa and c^t (no reference). The reference is used only for the descriptive
mechanism check c(R_ref | Gn).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["S2SR_SRC"])   # python3 -I ignores PYTHONPATH

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import ndimage

from s2sr.bands import GUIDE_BANDS, TARGET_BANDS
from s2sr.degrade import band_sigmas, degrade, upsample

MIN_PX = 500


def detail(z: torch.Tensor, sig) -> np.ndarray:
    """z: (C, H, W) -> z - U(D(z)) as numpy float64."""
    return (z[None] - upsample(degrade(z[None], sig)))[0].double().numpy()


def mask(valid: np.ndarray, k: int) -> np.ndarray:
    m = ndimage.binary_erosion(valid, structure=np.ones((3, 3), bool), iterations=k, border_value=0)
    m[:k], m[-k:], m[:, :k], m[:, -k:] = False, False, False, False
    return m


def mcorr(y: np.ndarray, Z: np.ndarray) -> float:
    """sqrt(R^2) of OLS with intercept of y (n,) on Z (n, p)."""
    X = np.column_stack([np.ones(len(y)), Z])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    vy = ((y - y.mean()) ** 2).sum()
    if vy <= 1e-20:
        return float("nan")
    return float(np.sqrt(max(0.0, 1.0 - (res ** 2).sum() / vy)))


def main(root: Path, mtf_path: Path, out: Path):
    mtf = yaml.safe_load(mtf_path.read_text())["mtf_nyquist"]
    sg, st = band_sigmas(mtf, GUIDE_BANDS), band_sigmas(mtf, TARGET_BANDS)
    tiles = pd.read_csv(root / "tiles.csv")
    tiles = tiles[tiles.status == "ok"]
    rows = []
    for _, t in tiles.iterrows():
        z = np.load(root / f"{t.key}.npz")
        g = torch.from_numpy(np.asarray(z["guide"], np.float32))
        x = torch.from_numpy(np.asarray(z["lr"], np.float32))
        ref = np.asarray(z["ref"], np.float32)
        v10 = z["valid"].astype(bool)
        v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
        m10, m20 = mask(v10, 8), mask(v20, 4)
        base = dict(key=str(t.key), unit=str(t.unit), n10=int(m10.sum()), n20=int(m20.sum()))
        if m10.sum() < MIN_PX or m20.sum() < MIN_PX:
            rows.append(dict(base, ok=False))
            continue
        gn = detail(g, sg)                                   # (4, 256, 256) native octave, 10 m
        gc = degrade(g[None], sg)[0]
        gt = detail(gc, sg)                                  # (4, 128, 128) training octave, 20 m
        xt = detail(x, st)                                   # (6, 128, 128) training octave, 20 m
        Gn = gn[:, m10].T
        Gt = gt[:, m20].T
        Xt = xt[:, m20].T
        r = dict(base, ok=True)
        cn, ct = [], []
        for i, b in enumerate(GUIDE_BANDS):
            others = [j for j in range(4) if j != i]
            cn.append(mcorr(Gn[:, i], Gn[:, others]))
            ct.append(mcorr(Gt[:, i], Gt[:, others]))
            r[f"cn_{b}"], r[f"ct_{b}"] = cn[-1], ct[-1]
        cn, ct = np.array(cn), np.array(ct)
        r["kappa"] = float(np.nanmedian(cn / ct))
        zc = lambda c: np.arctanh(np.clip(c, 1e-6, 1 - 1e-6))  # noqa: E731
        r["dz"] = float(np.nanmedian(zc(cn) - zc(ct)))
        # reference detail at native octave (descriptive mechanism check only)
        full_ref = ref.shape[0] == len(TARGET_BANDS)          # SEN2VENuS references have B5-B8A only
        if full_ref:
            rd = detail(torch.from_numpy(ref), st)
            vref = m10 & np.isfinite(ref).all(axis=0)
        for k, b in enumerate(TARGET_BANDS):
            r[f"cbt_{b}"] = mcorr(Xt[:, k], Gt)
            r[f"cbn_ref_{b}"] = (mcorr(rd[k][vref], gn[:, vref].T) if full_ref and vref.sum() >= MIN_PX
                                 else float("nan"))
        rows.append(r)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{out}: {len(rows)} tiles, ok={sum(r.get('ok', False) for r in rows)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
