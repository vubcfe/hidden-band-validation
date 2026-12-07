"""PREREG_PILOT v12.0 (exploratory): dose-response alpha*(c^t) over hidden bands B02, B03, B04, B08 (+ v8 B8A).
  python3 -I hb_v12.py cbt_real <hb_data.h5> <b20_B8A.h5> <out.csv>      # c^t of the real B8A vs B2-B4 (CPU)
  python3 -I hb_v12.py analyze <out.json> <bands_spec.json>
bands_spec.json: {"B08": {"summary": ".../hb_summary.json", "features": ".../features_B08.csv"}, ...,
                  "B8A_real": {"v8": ".../v8_summary.json", "cbt_csv": ".../cbt_B8A.csv"}}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
SPLITS = ("test", "test_ood", "sen2neon", "sen2venus")


def cbt_real(data, b20_file, out_csv, splits=("test", "test_ood", "sen2neon")):
    """Same definition as hb.evaluate features: multiple corr of the 40->20 detail of the 20 m band with the 40->20
    details of the guides (here the real B8A at 20 m and B2, B3, B4 degraded to 20 m)."""
    import h5py
    import torch
    import hb
    torch.set_num_threads(16)
    h, o = hb.split_bands("B08")                   # guides B2-B4, as in v8
    rows = []
    with h5py.File(data, "r") as f, h5py.File(b20_file, "r") as fb, torch.no_grad():
        for split in splits:
            g_all, b_all = f[f"{split}/g10"], fb[f"{split}/b20"]
            units = [u.decode() for u in f[f"{split}/unit"][:]]
            keys = [k.decode() for k in f[f"{split}/key"][:]] if f"{split}/key" in f else [str(i) for i in range(len(units))]
            for i in range(g_all.shape[0]):
                g10 = g_all[i].astype(np.float32) / hb.SCALE
                if f"{split}/scl" in f:
                    v20 = ~np.isin(f[f"{split}/scl"][i], hb.SCL_INVALID)
                    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
                else:
                    v10 = f[f"{split}/valid10"][i].astype(bool)
                    v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
                m20 = hb._erode(v20, 4)
                if m20.sum() < 500:
                    continue
                g = torch.from_numpy(np.ascontiguousarray(hb._fill(g10, v10)))
                h20 = torch.from_numpy(np.ascontiguousarray(hb._fill(b_all[i].astype(np.float32)[None] / hb.SCALE, v20)))
                gc = hb.degrade(g[o][None], [hb.SG] * 3)[0]
                Gt = hb._detail(gc, [hb.SG] * 3)[:, m20].T
                Ht = hb._detail(h20, [hb.SH])[0][m20]
                rows.append(dict(split=split, unit=units[i], key=keys[i], cbt=hb._mcorr(Ht, Gt)))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(out_csv, len(rows))


def _unit_median(df, col):
    return float(df.groupby("unit")[col].median().median())


def analyze(out, spec_file):
    spec = json.load(open(spec_file))
    rows = []
    for band, s in spec.items():
        if band == "B8A_real":
            continue
        summ = json.load(open(s["summary"]))
        feat = pd.read_csv(s["features"], dtype={"key": str})
        for split in SPLITS:
            if split not in summ:
                continue
            f = feat[feat.split == split].dropna(subset=["cbt"])
            rows.append(dict(band=band, split=split, a_star=summ[split]["alpha_star_in"],
                             oracle_gain=summ[split]["oracle_gain"], cbt_med=float(f.cbt.median()),
                             cbt_unit_med=_unit_median(f, "cbt"), n_tiles=len(f)))
    t = pd.DataFrame(rows)
    res = dict(table=t.to_dict(orient="records"), splits={})
    for split, x in t.groupby("split"):
        x = x.sort_values("band")
        r = dict(n_bands=len(x), spearman=float(spearmanr(x.cbt_med, x.a_star)[0]) if len(x) >= 3 else None)
        if len(x) >= 3:
            b, a = np.polyfit(x.cbt_med, x.a_star, 1)
            lobo = {}
            for band in x.band:
                y = x[x.band != band]
                bb, aa = np.polyfit(y.cbt_med, y.a_star, 1)
                z = x[x.band == band].iloc[0]
                lobo[band] = float(abs(aa + bb * z.cbt_med - z.a_star))
            r.update(fit_a=float(a), fit_b=float(b), lobo_abs_err=lobo, lobo_max=max(lobo.values()),
                     lobo_pass=bool(max(lobo.values()) <= 0.10))
            if "B8A_real" in spec:
                v8 = json.load(open(spec["B8A_real"]["v8"]))["splits"].get(split)
                c = pd.read_csv(spec["B8A_real"]["cbt_csv"], dtype={"key": str})
                c = c[c.split == split].dropna(subset=["cbt"])
                if v8 is not None and len(c):
                    cm = float(c.cbt.median())
                    r["B8A_real"] = dict(cbt_med=cm, a_corr=v8["a_corr"], a_pred=float(a + b * cm),
                                         abs_err=float(abs(a + b * cm - v8["a_corr"])))
        res["splits"][split] = r
    p = res["splits"].get("test_ood", {})
    res["prediction_order_test_ood"] = bool(p.get("spearman") is not None and p["spearman"] == 1.0)
    json.dump(res, open(out, "w"), indent=1)
    print(t.to_string())
    print(json.dumps(res["splits"], indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "cbt_real":
        cbt_real(*sys.argv[2:5])
    else:
        analyze(*sys.argv[2:4])
