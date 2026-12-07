"""PREREG_PILOT v13 C: test of the v8 proxy correction where the true answer is known.
Hidden B04, guides B02 + B08, proxy B03 (kept out of the input).
  python3 -I hb_v13c.py <out.json> proxy_B04_dropB03_s0.csv [...]
alpha* (HP-corr, unit mean, grid 0..1.5) for N-T (truth), N-P (np_), W-T (wt_), W-P (wp_);
alpha*_corr = a_NP * a_WT / a_WP. Criterion: |a_corr - a_NT| <= 0.05 on test_ood and test.
Also reports the HP-MSE versions (descriptive).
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
from hb_metrics import centred  # noqa: E402

KS = ("n", "su", "sr", "sf", "suu", "srr", "sff", "sur", "suf", "srf")


def a_corr(x, p):
    y = x[["unit", "seed"] + [p + k for k in KS]].rename(columns={p + k: k for k in KS})
    curve = [unit_mean(y.assign(h=hpc(y, a)), ["h"]).h.mean() for a in AGRID]
    return float(AGRID[int(np.nanargmax(curve))])


def a_mse(x, p):
    c = centred(x, p)
    return float((c["rf"] - c["ur"]) / c["rr"])


def main(out, files):
    d = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", f).group(1)))
                   for f in files], ignore_index=True)
    res = {"splits": {}}
    for split, x in d.groupby("split"):
        r = {}
        for tag, fn in (("corr", a_corr), ("mse", a_mse)):
            nt, np_, wt, wp = fn(x, ""), fn(x, "np_"), fn(x, "wt_"), fn(x, "wp_")
            cor = np_ * wt / wp
            r[tag] = dict(a_NT=nt, a_NP=np_, a_WT=wt, a_WP=wp, a_corr=cor, err_corr=cor - nt, err_uncorr=np_ - nt)
        r["per_seed_corr"] = {}
        for s, xs in x.groupby("seed"):
            nt, np_, wt, wp = (a_corr(xs, p) for p in ("", "np_", "wt_", "wp_"))
            r["per_seed_corr"][int(s)] = dict(a_NT=nt, a_corr=np_ * wt / wp)
        res["splits"][split] = r
    ok = all(abs(res["splits"][s]["corr"]["err_corr"]) <= 0.05 for s in ("test", "test_ood") if s in res["splits"])
    res["criterion_pass"] = bool(ok)
    json.dump(res, open(out, "w"), indent=1)
    for s, r in res["splits"].items():
        for tag in ("corr", "mse"):
            q = r[tag]
            print(f"{s:9s} {tag:4s} NT {q['a_NT']:.2f} NP {q['a_NP']:.2f} WT {q['a_WT']:.2f} WP {q['a_WP']:.2f} "
                  f"corr {q['a_corr']:.2f} err {q['err_corr']:+.3f} (uncorrected {q['err_uncorr']:+.3f})")
    print("criterion |err| <= 0.05 on test and test_ood:", ok)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
