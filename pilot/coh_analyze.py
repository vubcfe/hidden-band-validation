"""Pilot analysis of idea A (PREREG_PILOT.md v1.0).

  python3 -I coh_analyze.py <stats_dir> out/coh_features.csv out/

HP-corr from an earlier study by the author sufficient statistics (same `hpc` and aggregation as dg_analyze.py).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GUIDED = ["dsen2", "dsen2_ca_hpf", "edsr_g", "rcan_g", "lfc_guided"]
AGRID = np.round(np.arange(0, 1.5001, 0.01), 2)
NPERM = 200_000
RNG = np.random.default_rng(20261201)


def hpc(d: pd.DataFrame, a) -> np.ndarray:          # copied verbatim from dg_analyze.py
    a = np.asarray(a, float)
    n = d["n"].to_numpy(float)
    mu = (d.su.to_numpy() + a * d.sr.to_numpy()) / n
    mf = d.sf.to_numpy() / n
    cov = (d.suf.to_numpy() + a * d.srf.to_numpy()) / n - mu * mf
    vp = (d.suu.to_numpy() + 2 * a * d.sur.to_numpy() + a * a * d.srr.to_numpy()) / n - mu ** 2
    vf = d.sff.to_numpy() / n - mf ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c = cov / np.sqrt(vp * vf)
    c = np.where((vp <= 1e-20) & (vf > 1e-20), 0.0, c)
    return np.where(n > 0, c, np.nan)


def unit_means(df, cols):
    u = df.groupby(["method", "seed", "unit", "band"])[cols].mean().reset_index()
    u = u.groupby(["method", "seed", "unit"])[cols].mean().reset_index()
    return u.groupby(["method", "unit"])[cols].mean().reset_index()


def signflip_p(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    obs = abs(x.mean())
    if len(x) <= 16:
        s = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    else:
        s = RNG.choice([-1, 1], size=(NPERM, len(x)))
    return float((np.abs((s * x).mean(1)) >= obs - 1e-15).mean())


def holm(ps):
    ps = np.asarray(ps)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main(raw: Path, feat_csv: Path, out: Path, dataset: str = "sen2neon"):
    out.mkdir(parents=True, exist_ok=True)
    b = pd.concat([pd.read_csv(f) for f in sorted(raw.glob("*_bands.csv"))], ignore_index=True)
    b["key"] = b.key.astype(str)
    b = b[(b.protocol == "P3") & (b.dataset == dataset) & b.method.isin(GUIDED)].copy()
    f = pd.read_csv(feat_csv)
    f["key"] = f.key.astype(str)
    long = []
    for band in ["B05", "B06", "B07", "B8A", "B11", "B12"]:
        long.append(f[["key", "ok", "kappa", "dz", f"cbt_{band}", f"cbn_ref_{band}"]]
                    .rename(columns={f"cbt_{band}": "cbt", f"cbn_ref_{band}": "cbn_ref"}).assign(band=band))
    fl = pd.concat(long)
    b = b.merge(fl, on=["key", "band"], how="left", validate="many_to_one")
    summ = dict(n_rows=int(len(b)), n_missing_feat=int(b.kappa.isna().sum()), n_not_ok=int((b.ok == False).sum()))  # noqa: E712

    b["a_amp"] = b.rho * b.d_target / b.sd_r.where(b.sd_r > 1e-9)
    fallback = ~(b.ok.fillna(False).astype(bool)) | ~np.isfinite(b.kappa * b.cbt * b.a_amp)
    summ["n_fallback"] = int(fallback.sum())
    coh = np.clip(b.kappa * b.cbt * b.a_amp, 0, 1)
    b["a_coh"] = np.where(fallback, b.a_gsr_cap1, coh)
    # exploratory variants
    b["a_kap"] = np.where(fallback, b.a_gsr_cap1, np.clip(b.kappa * b.a_amp, 0, 1))
    b["a_cbt"] = np.where(fallback, b.a_gsr_cap1, np.clip(b.cbt * b.a_amp, 0, 1))
    zc = np.arctanh(np.clip(b.cbt, 1e-6, 1 - 1e-6))
    b["a_cohz"] = np.where(fallback, b.a_gsr_cap1, np.clip(np.tanh(zc + b.dz) * b.a_amp, 0, 1))
    # v2.0: one-factor model, common SNR decay across bands (PREREG v2.0)
    snr = lambda c: (lambda q: q ** 2 / (1 - q ** 2))(np.clip(c, 1e-4, 1 - 1e-6))  # noqa: E731
    G = ["B02", "B03", "B04", "B08"]
    gam = np.nanmedian(np.stack([snr(f[f"ct_{g}"]) / snr(f[f"cn_{g}"]) for g in G], 1), 1)
    f["gamma"] = gam
    b = b.merge(f[["key", "gamma"]], on="key", how="left", validate="many_to_one")
    S = snr(b.cbt) / b.gamma
    cn_hat = np.sqrt(S / (1 + S))
    fb2 = fallback | ~np.isfinite(cn_hat * b.a_amp)
    summ["n_fallback_snr"] = int(fb2.sum())
    b["cn_hat"] = cn_hat
    b["a_snr"] = np.where(fb2, b.a_gsr_cap1, np.clip(cn_hat * b.a_amp, 0, 1))

    for name, a in (("a1", 1.0), ("gsr", b.a_gsr_cap1), ("coh", b.a_coh), ("kap", b.a_kap), ("cbt", b.a_cbt),
                    ("cohz", b.a_cohz), ("snr", b.a_snr), ("a0", 0.0)):
        b[f"hp_{name}"] = hpc(b, a)

    # global in-sample oracle per (method, band), as an earlier study by the author
    orc = {}
    for (m, band), d in b.groupby(["method", "band"]):
        curve = [d.assign(h=hpc(d, a)).groupby(["seed", "unit"]).h.mean().groupby("unit").mean().mean() for a in AGRID]
        orc[(m, band)] = float(AGRID[int(np.nanargmax(curve))])
    b["a_or"] = [orc[(m, bb)] for m, bb in zip(b.method, b.band)]
    b["hp_oracle"] = hpc(b, b.a_or)
    # per-tile oracle (descriptive)
    H = np.stack([hpc(b, a) for a in AGRID], 1)
    b["a_tile_star"] = AGRID[np.nanargmax(np.where(np.isfinite(H), H, -9), 1)]

    cols = ["hp_a1", "hp_gsr", "hp_coh", "hp_kap", "hp_cbt", "hp_cohz", "hp_snr", "hp_a0", "hp_oracle"]
    u = unit_means(b, cols)
    u.to_csv(out / "site_means.csv", index=False)
    res = []
    for m in GUIDED:
        d = u[u.method == m]
        g = d[cols].mean()
        share = lambda k: float((g[k] - g.hp_a1) / (g.hp_oracle - g.hp_a1))  # noqa: E731
        diff = (d.hp_coh - d.hp_gsr).to_numpy()
        dsn = (d.hp_snr - d.hp_gsr).to_numpy()
        ds1 = (d.hp_snr - d.hp_a1).to_numpy()
        res.append(dict(method=m, n_sites=len(d), **{k: float(g[k]) for k in cols},
                        share_coh=share("hp_coh"), share_gsr=share("hp_gsr"), share_kap=share("hp_kap"),
                        share_cbt=share("hp_cbt"), share_cohz=share("hp_cohz"),
                        share_snr=share("hp_snr"), d_snr_gsr=float(dsn.mean()), npos_snr_gsr=int((dsn > 0).sum()),
                        p_snr_gsr=signflip_p(dsn), npos_snr_a1=int((ds1 >= 0).sum()),
                        d_coh_gsr=float(diff.mean()), n_pos=int((diff > 0).sum()), p_raw=signflip_p(diff)))
    res = pd.DataFrame(res)
    res["p_holm"] = holm(res.p_raw.to_numpy())
    res["P1"] = res.share_coh >= 0.5
    res["P2"] = (res.d_coh_gsr > 0) & (res.p_holm < 0.05)
    res.to_csv(out / "pilot_results.csv", index=False)
    summ["P1_n"] = int(res.P1.sum())
    summ["P2_n"] = int(res.P2.sum())
    summ["kill_n"] = int((res.share_coh < 0.25).sum())
    summ["verdict_v1"] = ("good" if summ["P1_n"] >= 4 and summ["P2_n"] >= 4
                          else "reject" if summ["kill_n"] >= 3 else "partial")
    ns = res.n_sites.max()
    res["V1"] = res.share_snr >= 0.5
    res["V2"] = res.npos_snr_gsr == res.n_sites
    res["V3"] = res.npos_snr_a1 == res.n_sites
    summ.update(V1_n=int(res.V1.sum()), V2_n=int(res.V2.sum()), V3_n=int(res.V3.sum()), n_sites=int(ns))
    summ["verdict_v2"] = "good" if min(summ["V1_n"], summ["V2_n"], summ["V3_n"]) >= 4 else "not_good"
    res.to_csv(out / "pilot_results.csv", index=False)
    # descriptive
    from scipy.stats import spearmanr
    desc = {}
    for m in GUIDED:
        d = b[(b.method == m) & b.ok.fillna(False).astype(bool)]
        desc[m] = dict(spearman_coh_tilestar=float(spearmanr(d.a_coh, d.a_tile_star, nan_policy="omit")[0]),
                       spearman_gsr_tilestar=float(spearmanr(d.a_gsr_cap1, d.a_tile_star, nan_policy="omit")[0]),
                       med_a_coh=float(d.a_coh.median()), med_a_gsr=float(d.a_gsr_cap1.median()),
                       med_a_tile_star=float(d.a_tile_star.median()), med_a_snr=float(d.a_snr.median()),
                       spearman_snr_tilestar=float(spearmanr(d.a_snr, d.a_tile_star, nan_policy="omit")[0]))
    summ["descriptive"] = desc
    fo = f[f.ok]
    summ["features"] = dict(kappa=fo.kappa.describe().round(4).to_dict(),
                            cn=fo[[c for c in fo if c.startswith("cn_")]].median().round(4).to_dict(),
                            ct=fo[[c for c in fo if c.startswith("ct_")]].median().round(4).to_dict(),
                            cbt=fo[[c for c in fo if c.startswith("cbt_")]].median().round(4).to_dict(),
                            cbn_ref=fo[[c for c in fo if c.startswith("cbn_ref_")]].median().round(4).to_dict())
    summ["gamma"] = f.gamma.describe().round(3).to_dict()
    summ["cn_hat_med_by_band"] = b.groupby("band").cn_hat.median().round(4).to_dict()
    pred = fl.assign(pred=fl.kappa * fl.cbt)
    summ["mechanism_pred_vs_ref"] = dict(med_pred=float(pred.pred.median()), med_ref=float(pred.cbn_ref.median()),
                                         spearman=float(spearmanr(pred.pred, pred.cbn_ref, nan_policy="omit")[0]))
    b.to_parquet(out / "tile_band.parquet") if False else None
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    pd.set_option("display.width", 250)
    print(res[["method", "n_sites", "hp_a1", "hp_gsr", "hp_coh", "hp_snr", "hp_oracle", "share_gsr", "share_coh",
               "share_cohz", "share_snr", "d_snr_gsr", "npos_snr_gsr", "p_snr_gsr", "npos_snr_a1", "P1", "P2", "V1", "V2",
               "V3"]].round(4).to_string())
    print(json.dumps({k: summ[k] for k in summ if k != "descriptive"}, indent=1))
    print(json.dumps(desc, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), *(sys.argv[4:5] or ["sen2neon"]))
