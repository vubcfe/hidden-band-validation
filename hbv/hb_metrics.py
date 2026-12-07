"""PREREG_PILOT v13 A (descriptive): metric panel for hidden-band networks.
  python3 -I hb_metrics.py <out.json> name=eval_s0.csv,eval_s1.csv,... [name2=...]
Per network and split (seeds pooled, per-tile centred HP statistics):
  a_corr   HP-corr-optimal alpha (unit-mean of per-tile corr, grid 0..1.5, as hb_analyze)
  a_mse    HP-MSE-optimal alpha, pooled over tiles: (S_rf - S_ur) / S_rr
  beta_u, beta_r   joint least squares of HP truth on (HP U, HP R)
  rmse at alpha in {1, 0.62, a_mse}, and rel. change vs alpha = 1
  transfer: a_mse calibrated on `test`, applied to the split: share of the oracle RMSE reduction obtained
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hb_analyze import AGRID, hpc, unit_mean  # noqa: E402


def centred(x, p=""):
    n = x[f"{p}n"]
    return dict(n=n.sum(), uu=(x[f"{p}suu"] - x[f"{p}su"] ** 2 / n).sum(),
                rr=(x[f"{p}srr"] - x[f"{p}sr"] ** 2 / n).sum(), ff=(x[f"{p}sff"] - x[f"{p}sf"] ** 2 / n).sum(),
                ur=(x[f"{p}sur"] - x[f"{p}su"] * x[f"{p}sr"] / n).sum(),
                uf=(x[f"{p}suf"] - x[f"{p}su"] * x[f"{p}sf"] / n).sum(),
                rf=(x[f"{p}srf"] - x[f"{p}sr"] * x[f"{p}sf"] / n).sum())


def rmse(c, a):
    return float(np.sqrt((c["ff"] - 2 * (c["uf"] + a * c["rf"]) + c["uu"] + 2 * a * c["ur"] + a * a * c["rr"]) / c["n"]))


def panel(d, p=""):
    out = {}
    cal = None
    if "test" in set(d.split):
        ct = centred(d[d.split == "test"], p)
        cal = (ct["rf"] - ct["ur"]) / ct["rr"]
    for split, x in d.groupby("split"):
        ks = ("n", "su", "sr", "sf", "suu", "srr", "sff", "sur", "suf", "srf")
        y = x[["split", "unit", "seed"] + [f"{p}{k}" for k in ks]].rename(columns={f"{p}{k}": k for k in ks})
        curve = [unit_mean(y.assign(h=hpc(y, a)), ["h"]).h.mean() for a in AGRID]
        c = centred(x, p)
        a_mse = (c["rf"] - c["ur"]) / c["rr"]
        A = np.array([[c["uu"], c["ur"]], [c["ur"], c["rr"]]])
        bu, br = np.linalg.solve(A, [c["uf"], c["rf"]])
        r1, r62, rm = rmse(c, 1.0), rmse(c, 0.62), rmse(c, a_mse)
        o = dict(a_corr=float(AGRID[int(np.nanargmax(curve))]), a_mse=float(a_mse), beta_u=float(bu), beta_r=float(br),
                 rmse_a1=r1, rmse_062=r62, rmse_amse=rm, rel_062=r62 / r1 - 1, rel_amse=rm / r1 - 1)
        if cal is not None:
            rc = rmse(c, cal)
            o.update(a_mse_cal_test=float(cal), rel_cal=rc / r1 - 1,
                     share_cal=float((r1 - rc) / (r1 - rm)) if r1 - rm > 1e-12 else float("nan"))
        out[split] = o
    return out


def main(out, specs):
    res = {}
    for spec in specs:
        name, files = spec.split("=", 1)
        d = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", f).group(1)))
                       for f in files.split(",")], ignore_index=True)
        res[name] = panel(d)
        if "wt_n" in d.columns:                                  # Wald octave (v13 B)
            res[name + "@wald"] = panel(d, "wt_")
    json.dump(res, open(out, "w"), indent=1)
    for name, r in res.items():
        for split, o in r.items():
            print(f"{name:14s} {split:9s} a_corr {o['a_corr']:.2f} a_mse {o['a_mse']:.2f} bU {o['beta_u']:.2f} "
                  f"bR {o['beta_r']:.2f} dRMSE(0.62) {o['rel_062']:+.3f} dRMSE(a_mse) {o['rel_amse']:+.3f}"
                  + (f" cal {o['a_mse_cal_test']:.2f} share_cal {o['share_cal']:.2f}" if "share_cal" in o else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
