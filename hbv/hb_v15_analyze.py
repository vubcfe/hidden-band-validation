"""PREREG_PILOT v15 analysis.
  python3 -I hb_v15_analyze.py main <out.json> <dir with v15_*.csv> [v13 dir]
  python3 -I hb_v15_analyze.py v4   <out.json> v4_s0.csv v4_s1.csv v4_s2.csv
Confirmatory (split `val`): V1 a*_MSE < 1 with block-bootstrap 95 % upper bound < 1; V2 HP-RMSE(a_cal) < HP-RMSE(1),
exact one-sided block sign-flip, Holm over 6 pairs; V3 a*_corr < 1 (bootstrap upper bound < 1).
Descriptive on every split: E2 truth shift, E3 full-resolution criteria, E4 full band / NDVI / annuli / HP sigma,
E6 bootstrap CIs, no-calibration null (0.85), realistic deployment (v13 D files).
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hb_analyze import AGRID, hpc  # noqa: E402
from hb_metrics import centred, rmse  # noqa: E402

PAIRS = {"dsen2": "B08_s", "edsr": "B08_edsr_s", "rcan": "B08_rcan_s", "B02": "B02_s", "B03": "B03_s", "B04": "B04_s"}
A_CAL = {"dsen2": 0.7925869961755033, "edsr": 0.7957907093383861, "rcan": 0.8700143065352166,
         "B02": 0.9209481398555933, "B03": 0.911970947155546, "B04": 0.9073627983949998}   # v13A_metrics.json, test
NB = 10_000
KS = ("n", "su", "sr", "sf", "suu", "srr", "sff", "sur", "suf", "srf")
AG = np.round(np.arange(0, 1.5001, 0.05), 2)


def load(files):
    return pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", str(f)).group(1)))
                      for f in files], ignore_index=True)


def unit_centred(x, p=""):
    """Per-unit sums (over tiles and seeds) of per-tile centred HP statistics."""
    n = x[f"{p}n"]
    c = pd.DataFrame(dict(unit=x.unit, n=n, uu=x[f"{p}suu"] - x[f"{p}su"] ** 2 / n,
                          rr=x[f"{p}srr"] - x[f"{p}sr"] ** 2 / n, ff=x[f"{p}sff"] - x[f"{p}sf"] ** 2 / n,
                          ur=x[f"{p}sur"] - x[f"{p}su"] * x[f"{p}sr"] / n, uf=x[f"{p}suf"] - x[f"{p}su"] * x[f"{p}sf"] / n,
                          rf=x[f"{p}srf"] - x[f"{p}sr"] * x[f"{p}sf"] / n))
    return c.groupby("unit").sum()


def unit_curves(x, p=""):
    """Per-unit HP-corr curve on AGRID (mean over tiles within seed, then over seeds), as hb_analyze.unit_mean."""
    y = x[["unit", "seed"] + [p + k for k in KS]].rename(columns={p + k: k for k in KS}).reset_index(drop=True)
    H = np.stack([hpc(y, a) for a in AGRID], 1)
    h = pd.DataFrame(H).assign(unit=y.unit.values, seed=y.seed.values)
    return h.groupby(["seed", "unit"]).mean().groupby("unit").mean()


def a_mse(c):
    return float((c["rf"].sum() - c["ur"].sum()) / c["rr"].sum())


def boot(uc, cur, rng):
    """Bootstrap over units: a*_MSE and a*_corr. Returns arrays."""
    nu = len(uc)
    idx = rng.integers(0, nu, size=(NB, nu))
    rf, ur, rr = uc.rf.values[idx].sum(1), uc.ur.values[idx].sum(1), uc.rr.values[idx].sum(1)
    am = (rf - ur) / rr
    C = cur.values
    ac = AGRID[np.nanargmax(np.stack([C[i].mean(0) for i in idx]), 1)]
    return am, ac


def unit_mse(uc, a):
    return (uc.ff - 2 * (uc.uf + a * uc.rf) + uc.uu + 2 * a * uc.ur + a * a * uc.rr) / uc.n


def signflip_one_sided(d):
    """Exact (n <= 16) one-sided sign-flip p for H1: mean(d) < 0."""
    d = np.asarray(d, float)
    obs = d.mean()
    if len(d) <= 16:
        s = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    else:
        s = np.random.default_rng(1).choice([-1, 1], size=(200_000, len(d)))
    return float(((s * d).mean(1) <= obs + 1e-15).mean())


def holm(ps):
    k = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, name in enumerate(k):
        run = max(run, min(1.0, (len(k) - i) * ps[name]))
        out[name] = run
    return out


def panel(x, name, rng):
    c = centred(x)
    uc, cur = unit_centred(x), unit_curves(x)
    am = a_mse(uc)
    ac = float(AGRID[int(np.nanargmax(cur.values.mean(0)))])
    bm, bc = boot(uc, cur, rng)
    A = np.array([[c["uu"], c["ur"]], [c["ur"], c["rr"]]])
    bu, br = np.linalg.solve(A, [c["uf"], c["rf"]])
    r1, rc, rm, r85 = (rmse(c, a) for a in (1.0, A_CAL[name], am, 0.85))
    o = dict(n_tiles=int(len(x) / x.seed.nunique()), n_units=int(len(uc)), seeds=int(x.seed.nunique()),
             a_mse=am, a_mse_ci=[float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
             a_corr=ac, a_corr_ci=[float(np.quantile(bc, 0.025)), float(np.quantile(bc, 0.975))],
             beta_u=float(bu), beta_r=float(br), rmse_a1=r1, rel_amse=rm / r1 - 1, rel_cal=rc / r1 - 1,
             rel_085=r85 / r1 - 1, abs_gain_amse=r1 - rm, abs_gain_cal=r1 - rc,
             share_cal=float((r1 - rc) / (r1 - rm)) if r1 - rm > 1e-12 else float("nan"),
             share_085=float((r1 - r85) / (r1 - rm)) if r1 - rm > 1e-12 else float("nan"))
    d = (unit_mse(uc, A_CAL[name]) - unit_mse(uc, 1.0)).values
    o.update(d_mse_units_mean=float(d.mean()), n_units_better=int((d < 0).sum()), p_v2=signflip_one_sided(d))
    # E2 truth shift and HP sigma
    for p in ("sh025_", "sh05_", "sh1_", "s1_", "s3_"):
        if p + "n" in x.columns:
            o[p + "a_mse"] = a_mse(unit_centred(x, p))
            o[p + "a_corr"] = float(AGRID[int(np.nanargmax(unit_curves(x, p).values.mean(0)))])
    # E3 full-resolution criteria (tile-weighted means over all seeds)
    for crit, best in (("ds", np.argmin), ("drho", np.argmin), ("rq", np.argmax)):
        cols = [f"{crit}_{a:.2f}" for a in AG]
        if cols[0] in x.columns:
            curve = x[cols].mean().values
            a_c = float(AG[int(best(curve))])
            o[f"{crit}_alpha"] = a_c
            o[f"{crit}_share"] = float((r1 - rmse(c, a_c)) / (r1 - rm)) if r1 - rm > 1e-12 else float("nan")
            o[f"{crit}_curve_ends"] = [float(curve[0]), float(curve[list(AG).index(1.0)]), float(curve[-1])]
    # E4 full band
    if "fb_n" in x.columns:
        n, ee, er, rr2 = (x[k].sum() for k in ("fb_n", "fb_ee", "fb_er", "fb_rr"))
        fb = lambda a: float(np.sqrt((ee + 2 * a * er + a * a * rr2) / n))  # noqa: E731
        o.update(fb_rmse_a1=fb(1.0), fb_rel_cal=fb(A_CAL[name]) / fb(1.0) - 1, fb_rel_amse=fb(am) / fb(1.0) - 1,
                 fb_a_opt=float(-er / rr2))
        o["annulus_gain"] = [float(x[f"an{k}_re"].sum() / x[f"an{k}_rr"].sum()) for k in range(6)]
    if "ndvi_n" in x.columns:
        nd = np.array([np.sqrt(x[f"ndvi_sse_{a:.2f}"].sum() / x.ndvi_n.sum()) for a in AG])
        k1, kc = list(AG).index(1.0), int(np.argmin(np.abs(AG - A_CAL[name])))
        o.update(ndvi_rmse_a1=float(nd[k1]), ndvi_rel_cal=float(nd[kc] / nd[k1] - 1),
                 ndvi_a_opt=float(AG[int(np.argmin(nd))]), ndvi_rel_opt=float(nd.min() / nd[k1] - 1))
    return o


def main(out, d15, d13=None):
    rng = np.random.default_rng(20261203)
    res = {"pairs": {}}
    for name, pre in PAIRS.items():
        files = sorted(Path(d15).glob(f"v15_{pre}[0-9].csv"))
        if not files:
            continue
        d = load(files)
        res["pairs"][name] = {split: panel(x.reset_index(drop=True), name, rng) for split, x in d.groupby("split")}
        res["pairs"][name]["files"] = [f.name for f in files]
    v = {k: r["val"] for k, r in res["pairs"].items() if "val" in r}
    hp = holm({k: o["p_v2"] for k, o in v.items()})
    for k, o in v.items():
        o["V1"] = bool(o["a_mse"] < 1 and o["a_mse_ci"][1] < 1)
        o["p_v2_holm"] = hp[k]
        o["V2"] = bool(o["d_mse_units_mean"] < 0 and hp[k] < 0.05)
        o["V3"] = bool(o["a_corr"] < 1 and o["a_corr_ci"][1] < 1)
    b08 = [k for k in ("dsen2", "edsr", "rcan") if k in v]
    npass = sum(v[k]["V1"] and v[k]["V2"] for k in b08)
    res["verdict"] = "confirmed" if npass == 3 else "partly_confirmed" if npass >= 2 else "not_confirmed"
    res["n_b08_pass"] = npass
    if d13:                                             # E6 realistic deployment (DSen2 B08, v13 D files)
        dep = {}
        for tag in ("mtf020", "mtf038", "shift1"):
            fs = sorted(Path(d13).glob(f"{tag}_dsen2_s[0-9].csv"))
            if not fs:
                continue
            d = load(fs)
            dep[tag] = {}
            for split, x in d.groupby("split"):
                c = centred(x)
                am = (c["rf"] - c["ur"]) / c["rr"]
                r1, rc, rm = rmse(c, 1.0), rmse(c, A_CAL["dsen2"]), rmse(c, am)
                dep[tag][split] = dict(a_mse=float(am), rel_nominal_cal=rc / r1 - 1, rel_oracle=rm / r1 - 1,
                                       share_nominal_cal=float((r1 - rc) / (r1 - rm)) if r1 - rm > 1e-12 else float("nan"))
        res["deployment_dsen2"] = dep
    json.dump(res, open(out, "w"), indent=1)
    for k, r in res["pairs"].items():
        for s, o in r.items():
            if s == "files":
                continue
            print(f"{k:6s} {s:9s} a_mse {o['a_mse']:.3f} [{o['a_mse_ci'][0]:.3f},{o['a_mse_ci'][1]:.3f}] "
                  f"a_corr {o['a_corr']:.2f} [{o['a_corr_ci'][0]:.2f},{o['a_corr_ci'][1]:.2f}] "
                  f"dRMSE cal {o['rel_cal']:+.3f} oracle {o['rel_amse']:+.3f} share_cal {o['share_cal']:.2f} "
                  f"p_v2 {o['p_v2']:.4f} better {o['n_units_better']}/{o['n_units']}")
    print("verdict", res["verdict"], {k: (o["V1"], o["V2"], o["V3"], round(o["p_v2_holm"], 4)) for k, o in v.items()})


def v4(out, files):
    """V4: DSen2 B08 trained under the Lanaras degradation (eval_oct CSVs). a*_MSE < 1 with bootstrap upper < 1
    on test_ood and sen2neon."""
    rng = np.random.default_rng(20261204)
    d = load(files)
    res = {}
    for split, x in d.groupby("split"):
        x = x.reset_index(drop=True)
        uc, cur = unit_centred(x), unit_curves(x)
        bm, bc = boot(uc, cur, rng)
        c = centred(x)
        am = a_mse(uc)
        r1, rm = rmse(c, 1.0), rmse(c, am)
        res[split] = dict(a_mse=am, a_mse_ci=[float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))],
                          a_corr=float(AGRID[int(np.nanargmax(cur.values.mean(0)))]),
                          a_corr_ci=[float(np.quantile(bc, 0.025)), float(np.quantile(bc, 0.975))],
                          rel_amse=rm / r1 - 1, a_mse_wald=a_mse(unit_centred(x, "wt_")))
    res["V4"] = bool(all(s in res and res[s]["a_mse"] < 1 and res[s]["a_mse_ci"][1] < 1 for s in ("test_ood", "sen2neon")))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "main":
        main(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        v4(sys.argv[2], sys.argv[3:])
