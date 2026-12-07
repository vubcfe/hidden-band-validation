"""Idea D (PREREG_PILOT v5.0): in-sensor conformal intervals for native-scale SR, calibrated on a hidden 10 m band.

  python hb_conformal.py dump <data.h5> <ckpt> <out.npz> --hide B08            # GPU host
  python3 -I hb_conformal.py analyze <out_dir> <dump_dir> <features_dir>     # CPU

dump: for each tile, up to 4096 pixels sampled uniformly inside stat_mask (rng seed 0): e = |y_h - yhat_h| at 10 m
(alpha = 1), sig = local sd (5x5, 10 m) of the band's own 40->20 detail (h20 - U(D(h20))) brought to 10 m.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

A_NOM = 0.10
DELTA = 1e-4
NPIX = 4096


def dump(data, ckpt, out, hide, splits=("test", "test_ood", "sen2neon", "sen2venus")):
    import h5py
    import torch
    from scipy import ndimage
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hb
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location=dev)
    model = hb.build(ck.get("arch", "dsen2")).to(dev).eval()
    model.load_state_dict(ck["model"])
    h, o = hb.split_bands(hide)
    E, S, SPL, UNIT, TILE = [], [], [], [], []
    EW, SW = [], []                                   # B-RS baseline: Wald (40->20) scores on the 'test' split
    with h5py.File(data, "r") as f, torch.no_grad():
        for split in splits:
            g_all = f[f"{split}/g10"]
            units = [u.decode() for u in f[f"{split}/unit"][:]]
            keys = ([k.decode() for k in f[f"{split}/key"][:]] if f"{split}/key" in f
                    else [str(i) for i in range(len(units))])
            for i in range(g_all.shape[0]):
                g10 = g_all[i].astype(np.float32) / hb.SCALE
                if f"{split}/scl" in f:
                    v20 = ~np.isin(f[f"{split}/scl"][i], hb.SCL_INVALID)
                    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
                else:
                    v10 = f[f"{split}/valid10"][i].astype(bool)
                g10 = hb._fill(g10, v10)
                g = torch.from_numpy(np.ascontiguousarray(g10))
                h20 = hb.degrade(g[None, [h]], [hb.SH])
                pred = model(h20.to(dev), g[None, o].to(dev)).float()[0, 0].cpu().numpy()
                y = g10[h]
                d20 = (h20 - hb.upsample(hb.degrade(h20, [hb.SH])))[0, 0].double().numpy()
                d10 = np.repeat(np.repeat(d20, 2, 0), 2, 1)
                mu = ndimage.uniform_filter(d10, 5)
                sig = np.sqrt(np.maximum(ndimage.uniform_filter(d10 * d10, 5) - mu * mu, 0))
                m = hb._stat_mask(v10)
                idx = np.flatnonzero(m.ravel())
                if idx.size < 64:
                    continue
                rng = np.random.default_rng(i)
                idx = rng.choice(idx, min(NPIX, idx.size), replace=False)
                if split == "test":                   # reduced-scale scores of the same network (PREREG v5.1)
                    lr40 = hb.degrade(h20, [hb.SH])
                    gd20 = hb.degrade(g[None, o], [hb.SG] * 3)
                    p20 = model(lr40.to(dev), gd20.to(dev)).float()[0, 0].cpu().numpy()
                    t20 = h20[0, 0].numpy()
                    d40 = (lr40 - hb.upsample(hb.degrade(lr40, [hb.SH])))[0, 0].double().numpy()
                    d20w = np.repeat(np.repeat(d40, 2, 0), 2, 1)
                    mw = ndimage.uniform_filter(d20w, 5)
                    sw = np.sqrt(np.maximum(ndimage.uniform_filter(d20w * d20w, 5) - mw * mw, 0))
                    v20 = v10.reshape(v10.shape[0] // 2, 2, v10.shape[1] // 2, 2).all(axis=(1, 3))
                    m20 = hb._stat_mask(v20, s=1.0)
                    iw = np.flatnonzero(m20.ravel())
                    if iw.size >= 64:
                        iw = rng.choice(iw, min(NPIX // 4, iw.size), replace=False)
                        EW.append(np.abs(t20.ravel()[iw] - p20.ravel()[iw]).astype(np.float32))
                        SW.append(sw.ravel()[iw].astype(np.float32))
                E.append(np.abs(y.ravel()[idx] - pred.ravel()[idx]).astype(np.float32))
                S.append(sig.ravel()[idx].astype(np.float32))
                n = idx.size
                SPL += [split] * n
                UNIT += [units[i]] * n
                TILE += [keys[i]] * n
    np.savez_compressed(out, e=np.concatenate(E), sig=np.concatenate(S), split=np.array(SPL), unit=np.array(UNIT),
                        tile=np.array(TILE), hide=hide,
                        e_wald=np.concatenate(EW) if EW else np.zeros(0, np.float32),
                        sig_wald=np.concatenate(SW) if SW else np.zeros(0, np.float32))
    print(out, len(SPL))


# ---------------------------------------------------------------- analysis
def _snr(c):
    q = np.clip(np.asarray(c, float), 1e-4, 1 - 1e-6)
    return q ** 2 / (1 - q ** 2)


def chat_by_tile(feat_csv):
    """Reference-free native-scale recoverability c_hat of the hidden band per (split, tile), SNR model v2.0."""
    import pandas as pd
    f = pd.read_csv(feat_csv, dtype={"key": str})
    gam = np.nanmedian(np.stack([_snr(f[f"ct{j}"]) / _snr(f[f"cn{j}"]) for j in range(3)], 1), 1)
    S = _snr(f.cbt) / gam
    f["chat"] = np.sqrt(S / (1 + S))
    return f[["split", "key", "chat"]]


def qhat(s, a=A_NOM):
    s = np.sort(s[np.isfinite(s)])
    n = s.size
    k = int(np.ceil((n + 1) * (1 - a))) - 1
    return float(s[min(k, n - 1)])


def analyze(out: Path, dump_dir: Path, feat_dir: Path):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    D = {}
    for f in sorted(dump_dir.glob("dump_*_s*.npz")):
        hide, seed = re.search(r"dump_(B\d+)_s(\d+)", f.name).groups()
        z = np.load(f)
        df = pd.DataFrame(dict(e=z["e"], sig=z["sig"], split=z["split"], unit=z["unit"], tile=z["tile"]))
        ch = chat_by_tile(feat_dir / f"features_{hide}.csv").rename(columns={"key": "tile"})
        df = df.merge(ch, on=["split", "tile"], how="left")
        df["s"] = df.e / (df.sig + DELTA)
        df.attrs["s_wald"] = z["e_wald"] / (z["sig_wald"] + DELTA) if "e_wald" in z else np.zeros(0)
        D[(hide, int(seed))] = df
    res = dict(nominal=1 - A_NOM, in_band={}, transfer={}, describe={})
    # C1: in-band validity (calibrate on test, evaluate elsewhere)
    for (hide, seed), df in D.items():
        cal = df[df.split == "test"]
        q = qhat(cal.s.to_numpy())
        r = {}
        for sp in ("test_ood", "sen2neon", "sen2venus"):
            x = df[df.split == sp]
            cov_u = (x.s <= q).groupby(x.unit).mean()
            r[sp] = dict(coverage=float((x.s <= q).mean()), unit_p10=float(cov_u.quantile(0.1)),
                         width_mean=float((2 * q * (x.sig + DELTA)).mean()), n_units=int(cov_u.size))
            by = pd.qcut(x.chat, 3, labels=["low", "mid", "high"])
            r[sp]["by_chat_tercile"] = (x.s <= q).groupby(by, observed=True).mean().round(4).to_dict()
        sw = df.attrs.get("s_wald", np.zeros(0))
        if sw.size:                                   # B-RS: calibrated at reduced scale, applied at native scale
            q_rs = qhat(sw)
            x = df[df.split == "test_ood"]
            r["B_RS"] = dict(qhat_reduced=q_rs, coverage_native_test_ood=float((x.s <= q_rs).mean()))
        res["in_band"][f"{hide}_s{seed}"] = dict(qhat=q, **r)
    # C2: cross-band transfer, calibrate on band h (test), evaluate band b (test_ood); seeds paired
    for (hc, sc), cal_df in D.items():
        for (hb_, sb), ev_df in D.items():
            if hc == hb_ or sc != sb:
                continue
            cal = cal_df[cal_df.split == "test"]
            q = qhat(cal.s.to_numpy())
            ch_h = float(np.nanmedian(cal.chat))
            x = ev_df[ev_df.split == "test_ood"]
            ch_b = float(np.nanmedian(x.chat))
            q_adj = q * np.sqrt(1 - ch_b ** 2) / np.sqrt(1 - ch_h ** 2)
            # exploratory: per-tile adjustment
            s_tile = x.s / np.sqrt(1 - x.chat.clip(upper=0.999) ** 2)
            q_tile = qhat((cal.s / np.sqrt(1 - cal.chat.clip(upper=0.999) ** 2)).to_numpy())
            res["transfer"][f"{hc}->{hb_}_s{sc}"] = dict(
                q_cal=q, chat_cal=ch_h, chat_eval=ch_b, q_adj=float(q_adj),
                cov_unadjusted=float((x.s <= q).mean()), cov_adjusted=float((x.s <= q_adj).mean()),
                cov_tile_adjusted_explor=float((s_tile <= q_tile).mean()),
                cov_mondrian_oracle_explor=float((x.s <= qhat(ev_df[ev_df.split == "test"].s.to_numpy())).mean()))
    tr = res["transfer"]
    if tr:
        dirs = {}
        for k, v in tr.items():
            d = k.split("_s")[0]
            dirs.setdefault(d, []).append(v)
        c2 = {}
        for d, vs in dirs.items():
            ca = float(np.mean([v["cov_adjusted"] for v in vs]))
            cu = float(np.mean([v["cov_unadjusted"] for v in vs]))
            c2[d] = dict(cov_adjusted=ca, cov_unadjusted=cu,
                         ok=bool(abs(ca - 0.9) <= 0.02 and abs(ca - 0.9) < abs(cu - 0.9)))
        res["C2"] = dict(by_direction=c2, passed=bool(len(c2) == 2 and all(v["ok"] for v in c2.values())))
    c1 = {}
    for hide in sorted({k[0] for k in D}):
        covs = [res["in_band"][f"{hide}_s{s}"][sp]["coverage"] for (h, s) in D if h == hide
                for sp in ("test_ood", "sen2neon")]
        c1[hide] = dict(mean_cov=float(np.mean(covs)), all_in_range=bool(all(0.88 <= c <= 0.92 for c in covs)))
    res["C1"] = dict(by_band=c1, passed=bool(c1 and all(v["all_in_range"] for v in c1.values())))
    res["verdict"] = "good" if res["C1"]["passed"] and res.get("C2", {}).get("passed") else "not_good"
    (out / "conformal_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("C1", "C2", "verdict") if k in res}, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--hide", default="B08")
    a = ap.parse_args()
    if a.cmd == "dump":
        dump(a.args[0], a.args[1], a.args[2], a.hide)
    elif a.cmd == "analyze":
        analyze(Path(a.args[0]), Path(a.args[1]), Path(a.args[2]))
