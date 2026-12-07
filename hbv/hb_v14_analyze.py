"""PREREG_PILOT v14 analysis (public DSen2, B8A output, B08 proxy).
  python3 -I hb_v14_analyze.py <out.json> pub_dsen2_*.csv
P1: a*_corr < 0.90 on test_ood and sen2neon (HP-corr, pooled). P2: HP-corr vs B08 at a = a*_corr(test) > at a = 1
on test_ood blocks, sign-flip p < 0.05. Descriptive: a*_WT, per-tile a*_NP, Wald RMSE network vs bilinear.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hb_analyze import AGRID, hpc, signflip_p, unit_mean  # noqa: E402
from hb_v8 import view  # noqa: E402


def astar(x, p):
    v = view(x, p)
    curve = np.array([unit_mean(x[["seed", "unit"]].assign(h=hpc(v, a)), ["h"]).h.mean() for a in AGRID])
    return float(AGRID[int(np.nanargmax(curve))]), curve


def main(out, files):
    d = pd.concat([pd.read_csv(f, dtype={"key": str}) for f in files], ignore_index=True).assign(seed=0)
    res = {"splits": {}}
    for split, x in d.groupby("split"):
        x = x.reset_index(drop=True)
        a_np, c_np = astar(x, "np_")
        a_wt, _ = astar(x, "wt_")
        a_wp, _ = astar(x, "wp_")
        v = view(x, "np_")
        tile = np.array([AGRID[int(np.nanargmax(hpc(v.iloc[[i]], AGRID)))] for i in range(len(v))])
        res["splits"][split] = dict(
            n_tiles=int(len(x)), n_units=int(x.unit.nunique()), a_np=a_np, a_wt=a_wt, a_wp=a_wp,
            a_corr=a_np * a_wt / a_wp, hp_np_a1=float(c_np[AGRID == 1.0][0]), hp_np_oracle=float(np.nanmax(c_np)),
            med_a_tile_np=float(np.median(tile)),
            wald_rmse_ratio_b8a=float(x.rmse_net_b8a.mean() / x.rmse_bil_b8a.mean()),
            wald_rmse_ratio_all=float(x.rmse_net_all.mean() / x.rmse_bil_all.mean()))
    a_cal = res["splits"]["test"]["a_corr"]
    res["a_cal_test"] = a_cal
    for split in ("test_ood", "sen2neon"):
        if split not in res["splits"]:
            continue
        x = d[d.split == split].reset_index(drop=True)
        v = view(x, "np_")
        u = unit_mean(x[["seed", "unit"]].assign(hc=hpc(v, a_cal), h1=hpc(v, 1.0)), ["hc", "h1"])
        diff = (u.hc - u.h1).to_numpy()
        res["splits"][split].update(d_cal_minus_1=float(diff.mean()), npos=int((diff > 0).sum()),
                                    p_cal_vs_1=signflip_p(diff))
    s = res["splits"]
    res["P1"] = bool(all(k in s and s[k]["a_corr"] < 0.90 for k in ("test_ood", "sen2neon")))
    o = s.get("test_ood", {})
    res["P2"] = bool(o and o["d_cal_minus_1"] > 0 and o["p_cal_vs_1"] < 0.05)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
