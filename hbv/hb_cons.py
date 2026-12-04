"""PREREG_PILOT v9.0 (exploratory): reference-free full-scale consistency gain.
alpha_cons = argmin ||D(U x + a R) - x||^2 at 20 m  ->  a = -<e0, dR> / <dR, dR>, e0 = D(U x) - x, dR = D(R).
  python3 -I hb_cons.py dump <data.h5> <ckpt> <out.csv> --hide B08       (inference; CPU allowed)
  python3 -I hb_cons.py analyze <out.json> <features.csv> <eval_dir> <cons_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def dump(data, ckpt, out_csv, hide, splits=("test", "test_ood", "sen2neon")):
    import h5py
    import torch
    import hb
    torch.set_num_threads(16)
    s = torch.load(ckpt, map_location="cpu")
    model = hb.build(s.get("arch", "dsen2")).eval()
    model.load_state_dict(s["model"])
    h, o = hb.split_bands(hide)
    rows = []
    with h5py.File(data, "r") as f, torch.no_grad():
        for split in splits:
            g_all = f[f"{split}/g10"]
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
                if hb._stat_mask(v10).sum() < 64:          # same tile filter as hb.evaluate
                    continue
                g10 = hb._fill(g10, v10)
                g = torch.from_numpy(np.ascontiguousarray(g10))
                h20 = hb.degrade(g[[h]][None], [hb.SH])
                u = hb.upsample(h20)
                R = model(h20, g[o][None]) - u
                e0 = (hb.degrade(u, [hb.SH]) - h20)[0, 0].double().numpy()
                dR = hb.degrade(R, [hb.SH])[0, 0].double().numpy()
                m = hb._erode(v20, 4)
                rows.append(dict(split=split, key=keys[i], ed=float((e0[m] * dR[m]).sum()),
                                 dd=float((dR[m] * dR[m]).sum())))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(out_csv, len(rows))


def analyze(out, eval_dir, cons_dir):
    from hb_analyze import hpc, signflip_p, unit_mean
    parts = []
    for f in sorted(Path(cons_dir).glob("cons_*_s*.csv")):
        seed = int(re.search(r"_s(\d+)", f.name).group(1))
        c = pd.read_csv(f, dtype={"key": str})
        e = pd.read_csv(next(Path(eval_dir).glob(f"**/eval_B08_s{seed}.csv")), dtype={"key": str})
        parts.append(e.merge(c, on=["split", "key"], how="inner", validate="one_to_one").assign(seed=seed))
    d = pd.concat(parts, ignore_index=True)
    d["a_tile"] = np.clip(-d.ed / d.dd.where(d.dd > 0), 0, 1.5).fillna(1.0)
    t = d[d.split == "test"]
    a_pool = float(np.clip(-t.ed.sum() / t.dd.sum(), 0, 1.5))
    d["hp_a1"], d["hp_062"] = hpc(d, 1.0), hpc(d, 0.62)
    d["hp_cons_tile"], d["hp_cons_pool"] = hpc(d, d.a_tile), hpc(d, a_pool)
    from hb_analyze import AGRID
    res = dict(a_cons_pool_test=a_pool, splits={})
    for split, x in d.groupby("split"):
        curve = [unit_mean(x.assign(h=hpc(x, a)), ["h"]).h.mean() for a in AGRID]
        hp_or = float(np.nanmax(curve))
        u = unit_mean(x, ["hp_a1", "hp_062", "hp_cons_tile", "hp_cons_pool"])
        g = u.mean()
        gain = hp_or - g.hp_a1
        diff = (u.hp_cons_tile - u.hp_062).to_numpy()
        res["splits"][split] = dict(
            med_a_cons_tile=float(x.a_tile.median()),
            share_062=float((g.hp_062 - g.hp_a1) / gain), share_cons_tile=float((g.hp_cons_tile - g.hp_a1) / gain),
            share_cons_pool=float((g.hp_cons_pool - g.hp_a1) / gain),
            cons_tile_minus_062=float(diff.mean()), npos=int((diff > 0).sum()), p=signflip_p(diff))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--hide", default="B08")
    a = ap.parse_args()
    if a.cmd == "dump":
        dump(a.args[0], a.args[1], a.args[2], a.hide)
    else:
        analyze(*a.args)
