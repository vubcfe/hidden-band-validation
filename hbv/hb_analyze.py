"""Analysis of round 4 (PREREG_PILOT v4.0).
  python3 -I hb_analyze.py <out_dir> features_B08.csv eval_B08_s0.csv [eval_B08_s1.csv ...]"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AGRID = np.round(np.arange(0, 1.5001, 0.01), 2)
RNG = np.random.default_rng(20261201)


def hpc(d, a):
    a = np.asarray(a, float)
    n = d["n"].to_numpy(float)
    mu = (d.su.to_numpy() + a * d.sr.to_numpy()) / n
    mf = d.sf.to_numpy() / n
    cov = (d.suf.to_numpy() + a * d.srf.to_numpy()) / n - mu * mf
    vp = (d.suu.to_numpy() + 2 * a * d.sur.to_numpy() + a * a * d.srr.to_numpy()) / n - mu ** 2
    vf = d.sff.to_numpy() / n - mf ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c = cov / np.sqrt(vp * vf)
    return np.where((vp <= 1e-20) & (vf > 1e-20), 0.0, c)


def snr(c):
    q = np.clip(np.asarray(c, float), 1e-4, 1 - 1e-6)
    return q ** 2 / (1 - q ** 2)


def signflip_p(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    obs = abs(x.mean())
    s = (np.array(list(itertools.product([-1, 1], repeat=len(x)))) if len(x) <= 16
         else RNG.choice([-1, 1], size=(200_000, len(x))))
    return float((np.abs((s * x).mean(1)) >= obs - 1e-15).mean())


def unit_mean(d, cols):
    return d.groupby(["seed", "unit"])[cols].mean().groupby("unit").mean()


def main(out: Path, feat_csv, files):
    out.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(feat_csv, dtype={"key": str})
    d = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", f).group(1)))
                   for f in files])
    d = d.merge(feat.drop(columns=["unit"]), on=["split", "key"], how="left", validate="many_to_one")
    ok = d.cbt.notna()
    a_amp = d.rho * d.d_target / d.sd_r.where(d.sd_r > 1e-9)
    cn = d[["cn0", "cn1", "cn2"]].to_numpy()
    ct = d[["ct0", "ct1", "ct2"]].to_numpy()
    kappa = np.nanmedian(cn / ct, 1)
    gamma = np.nanmedian(snr(ct) / snr(cn), 1)
    S = snr(d.cbt) / gamma
    d["a_gsr"] = np.clip(a_amp.fillna(1.0), 0, 1)
    d["a_coh"] = np.where(ok, np.clip(kappa * d.cbt * a_amp, 0, 1), d.a_gsr)
    d["a_snr"] = np.where(ok & np.isfinite(S), np.clip(np.sqrt(S / (1 + S)) * a_amp, 0, 1), d.a_gsr)
    for k, a in (("a1", 1.0), ("a0", 0.0), ("gsr", d.a_gsr), ("coh", d.a_coh), ("snr", d.a_snr)):
        d[f"hp_{k}"] = hpc(d, a)
    H = np.stack([hpc(d, a) for a in AGRID], 1)
    d["a_tile_star"] = AGRID[np.nanargmax(np.where(np.isfinite(H), H, -9), 1)]
    res = {}
    for split, x in d.groupby("split"):
        curve = [unit_mean(x.assign(h=hpc(x, a)), ["h"]).h.mean() for a in AGRID]
        k = int(np.nanargmax(curve))
        a_or = float(AGRID[k])
        x = x.assign(hp_oracle=hpc(x, a_or))
        cols = ["hp_a1", "hp_a0", "hp_gsr", "hp_coh", "hp_snr", "hp_oracle"]
        u = unit_mean(x, cols)
        g = u.mean()
        gain = float(g.hp_oracle - g.hp_a1)
        sh = lambda c: float((g[c] - g.hp_a1) / gain) if gain > 1e-9 else float("nan")  # noqa: E731
        diff = (u.hp_snr - u.hp_gsr).to_numpy()
        res[split] = dict(n_units=len(u), n_tiles=int(len(x) / x.seed.nunique()), alpha_star_in=a_or,
                          oracle_gain=gain, **{c: float(g[c]) for c in cols},
                          share_gsr=sh("hp_gsr"), share_coh=sh("hp_coh"), share_snr=sh("hp_snr"),
                          d_snr_gsr=float(diff.mean()), npos=int((diff > 0).sum()), p_snr_gsr=signflip_p(diff),
                          med_a_snr=float(x.a_snr.median()), med_a_gsr=float(x.a_gsr.median()),
                          med_a_tile_star=float(x.a_tile_star.median()),
                          spearman_snr=float(spearmanr(x.a_snr, x.a_tile_star, nan_policy="omit")[0]),
                          spearman_gsr=float(spearmanr(x.a_gsr, x.a_tile_star, nan_policy="omit")[0]))
    t = res.get("test", {})
    res["H_A_overinjection"] = bool(t and t["alpha_star_in"] < 0.9)
    gate = bool(t and t["oracle_gain"] >= 0.005)
    hb_i = gate and all(res.get(s, {}).get("share_snr", 0) >= 0.5 for s in ("test", "test_ood"))
    hb_ii = gate and res.get("test_ood", {}).get("d_snr_gsr", -1) > 0 and res["test_ood"]["p_snr_gsr"] < 0.05
    res.update(H_B_gate=gate, H_B_i=bool(hb_i), H_B_ii=bool(hb_ii), verdict="good" if hb_i and hb_ii else "not_good",
               seeds=sorted(d.seed.unique().tolist()))
    (out / "hb_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
