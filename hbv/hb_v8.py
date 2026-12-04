"""PREREG_PILOT v8.0: does the hidden-band alpha (0.62) hold for a real 20 m band (B8A, proxy reference B08)?
  python3 -I hb_v8.py <out.json> eval_B8A_s0.csv [eval_B8A_s1.csv ...]"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hb_analyze import AGRID, hpc, signflip_p, unit_mean  # noqa: E402

A_HBV = 0.62
TOL = 0.15


def view(d, p):
    cols = ["n", "su", "sr", "sf", "suu", "srr", "sff", "sur", "suf", "srf"]
    return pd.DataFrame({c: d[p + c].to_numpy() for c in cols})


def astar(x, p):
    v = view(x, p)
    curve = np.array([unit_mean(x[["seed", "unit"]].assign(h=hpc(v, a)), ["h"]).h.mean() for a in AGRID])
    k = int(np.nanargmax(curve))
    return float(AGRID[k]), curve


def main(out, files):
    d = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", f).group(1)))
                   for f in files], ignore_index=True)
    res = dict(a_hbv=A_HBV, splits={})
    for split, x in d.groupby("split"):
        x = x.reset_index(drop=True)
        a_np, c_np = astar(x, "")
        a_wt, _ = astar(x, "wt_")
        a_wp, _ = astar(x, "wp_")
        a_corr = a_np * a_wt / a_wp if a_wp > 0 else float("nan")
        v = view(x, "")
        u = unit_mean(x[["seed", "unit"]].assign(h62=hpc(v, A_HBV), h1=hpc(v, 1.0)), ["h62", "h1"])
        diff = (u.h62 - u.h1).to_numpy()
        per_seed = {}
        for s, xs in x.groupby("seed"):
            xs = xs.reset_index(drop=True)
            per_seed[int(s)] = dict(a_np=astar(xs, "")[0], a_wt=astar(xs, "wt_")[0], a_wp=astar(xs, "wp_")[0])
            ps = per_seed[int(s)]
            ps["a_corr"] = ps["a_np"] * ps["a_wt"] / ps["a_wp"] if ps["a_wp"] > 0 else float("nan")
        res["splits"][split] = dict(
            n_units=int(len(u)), a_np=a_np, a_wt=a_wt, a_wp=a_wp, a_corr=a_corr,
            hp_np_a1=float(c_np[AGRID == 1.0][0]), hp_np_a62=float(c_np[AGRID == A_HBV][0]),
            hp_np_oracle=float(np.nanmax(c_np)), d62_minus_1=float(diff.mean()), npos=int((diff > 0).sum()),
            p_62_vs_1=signflip_p(diff), c_proxy_wald_median=float(x.c_proxy_wald.median()), per_seed=per_seed)
    t, o = res["splits"].get("test", {}), res["splits"].get("test_ood", {})
    res["T1"] = bool(t and o and abs(t["a_corr"] - A_HBV) <= TOL and abs(o["a_corr"] - A_HBV) <= TOL)
    res["T2"] = bool(o and o["d62_minus_1"] > 0 and o["p_62_vs_1"] < 0.05)
    res["verdict"] = "transfers" if res["T1"] and res["T2"] else "does_not_transfer"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
