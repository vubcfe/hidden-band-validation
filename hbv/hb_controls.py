"""PREREG_PILOT v7.0 (exploratory): constant-alpha controls, per-tile oracle, block bootstrap, Holm.
  python3 -I hb_controls.py <out.json> features.csv eval_s0.csv [eval_s1.csv ...]"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from hb_analyze import AGRID, hpc, signflip_p, snr, unit_mean  # noqa: E402

B = 2000


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main(out, feat_csv, files):
    feat = pd.read_csv(feat_csv, dtype={"key": str})
    d = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", f).group(1)))
                   for f in files])
    d = d.merge(feat.drop(columns=["unit"]), on=["split", "key"], how="left", validate="many_to_one")
    ok = d.cbt.notna()
    a_amp = d.rho * d.d_target / d.sd_r.where(d.sd_r > 1e-9)
    gamma = np.nanmedian(snr(d[["ct0", "ct1", "ct2"]].to_numpy()) / snr(d[["cn0", "cn1", "cn2"]].to_numpy()), 1)
    S = snr(d.cbt) / gamma
    chat = np.sqrt(S / (1 + S))
    d["a_gsr"] = np.clip(a_amp.fillna(1.0), 0, 1)
    d["a_snr"] = np.where(ok & np.isfinite(S), np.clip(chat * a_amp, 0, 1), d.a_gsr)
    d["a_chat"] = np.where(ok & np.isfinite(S), chat, 1.0)
    # (a) constant alpha calibrated in-sensor on 'test'
    xt = d[d.split == "test"]
    curve = [unit_mean(xt.assign(h=hpc(xt, a)), ["h"]).h.mean() for a in AGRID]
    a_test = float(AGRID[int(np.nanargmax(curve))])
    H = np.stack([hpc(d, a) for a in AGRID], 1)
    d["hp_tile_oracle"] = np.nanmax(np.where(np.isfinite(H), H, -9), 1)
    for k, a in (("a1", 1.0), ("const_test", a_test), ("const05", 0.5), ("gsr", d.a_gsr), ("snr", d.a_snr),
                 ("chat", d.a_chat)):
        d[f"hp_{k}"] = hpc(d, a)
    rng = np.random.default_rng(20261202)
    res = dict(a_const_test=a_test, splits={})
    pvals, keys = [], []
    for split, x in d.groupby("split"):
        cols = [c for c in x.columns if c.startswith("hp_")]
        u = unit_mean(x, cols)
        curve = [unit_mean(x.assign(h=hpc(x, a)), ["h"]).h.mean() for a in AGRID]
        hp_or = float(np.nanmax(curve))
        g = u.mean()
        gain = hp_or - g.hp_a1
        gain_t = g.hp_tile_oracle - g.hp_a1
        r = dict(n_units=len(u), hp_oracle_const=hp_or, **{c: float(g[c]) for c in cols})
        for m in ("const_test", "const05", "gsr", "snr", "chat"):
            r[f"share_{m}"] = float((g[f"hp_{m}"] - g.hp_a1) / gain)
            r[f"share_tile_{m}"] = float((g[f"hp_{m}"] - g.hp_a1) / gain_t)
        for m in ("snr", "chat"):
            diff = (u[f"hp_{m}"] - u.hp_const_test).to_numpy()
            idx = rng.integers(0, len(diff), (B, len(diff)))
            bs = diff[idx].mean(1)
            p = signflip_p(diff)
            r[f"{m}_minus_const"] = dict(mean=float(diff.mean()), ci95=[float(np.quantile(bs, .025)),
                                                                        float(np.quantile(bs, .975))],
                                         npos=int((diff > 0).sum()), p=p)
            if split != "test":
                pvals.append(p)
                keys.append((split, m))
        res["splits"][split] = r
    for (split, m), pa in zip(keys, holm(pvals)):
        res["splits"][split][f"{m}_minus_const"]["p_holm"] = float(pa)
    json.dump(res, open(out, "w"), indent=1)
    for s, r in res["splits"].items():
        print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k.startswith("share")})
        for m in ("snr", "chat"):
            print("   ", m, "- const_test:", {k: (np.round(v, 4).tolist() if not isinstance(v, int) else v)
                                              for k, v in r[f"{m}_minus_const"].items()})
    print("a_const_test", a_test)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
