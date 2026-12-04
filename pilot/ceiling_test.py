"""PREREG_PILOT v3.0: T1 leave-one-guide-out (no reference) and T2 (reference own detail, SEN2NEON)."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
G = ["B02", "B03", "B04", "B08"]
snr = lambda c: (lambda q: q**2/(1-q**2))(np.clip(np.asarray(c, float), 1e-4, 1-1e-6))
inv = lambda S: np.sqrt(S/(1+S))
out = {}
for name, path in (("sen2neon", "out/coh_features.csv"), ("sen2venus", "out_venus/coh_features.csv")):
    f = pd.read_csv(path); f = f[f.ok]
    t1 = {}
    for i in G:
        o = [j for j in G if j != i]
        gam = np.nanmedian(np.stack([snr(f[f"ct_{j}"])/snr(f[f"cn_{j}"]) for j in o], 1), 1)
        kap = np.nanmedian(np.stack([f[f"cn_{j}"]/f[f"ct_{j}"] for j in o], 1), 1)
        c, ct = f[f"cn_{i}"].to_numpy(), f[f"ct_{i}"].to_numpy()
        preds = {"keep": ct, "ratio": np.clip(ct*kap, 0, 1), "snr": inv(snr(ct)/gam)}
        t1[i] = {k: dict(mae=float(np.nanmean(np.abs(p-c))), bias=float(np.nanmean(p-c)),
                         spearman=float(spearmanr(p, c, nan_policy="omit")[0])) for k, p in preds.items()}
        t1[i]["true_median"] = float(np.nanmedian(c))
    b8 = t1["B08"]
    t1["pass"] = bool(b8["snr"]["mae"] < 0.05 and b8["snr"]["mae"] < min(b8["keep"]["mae"], b8["ratio"]["mae"])
                      and b8["snr"]["spearman"] >= 0.6)
    out[name] = {"T1": t1}
    if name == "sen2neon":
        gam = np.nanmedian(np.stack([snr(f[f"ct_{j}"])/snr(f[f"cn_{j}"]) for j in G], 1), 1)
        P, R, K = [], [], []
        for bd in ["B05", "B06", "B07", "B8A", "B11", "B12"]:
            P.append(inv(snr(f[f"cbt_{bd}"])/gam)); R.append(f[f"cbn_ref_{bd}"].to_numpy()); K.append(f.kappa*f[f"cbt_{bd}"])
        P, R, K = np.concatenate(P), np.concatenate(R), np.concatenate(K)
        t2 = dict(spearman_snr=float(spearmanr(P, R, nan_policy="omit")[0]), mae_snr=float(np.nanmean(np.abs(P-R))),
                  spearman_ratio=float(spearmanr(K, R, nan_policy="omit")[0]), mae_ratio=float(np.nanmean(np.abs(K-R))),
                  med_pred=float(np.nanmedian(P)), med_ref=float(np.nanmedian(R)))
        t2["pass"] = bool(t2["spearman_snr"] >= 0.5 and t2["spearman_snr"] > t2["spearman_ratio"])
        out[name]["T2"] = t2
out["verdict"] = "good" if out["sen2neon"]["T1"]["pass"] and out["sen2venus"]["T1"]["pass"] and out["sen2neon"]["T2"]["pass"] else "not_good"
open("out/ceiling_v3.json", "w").write(json.dumps(out, indent=1))
for ds in ("sen2neon", "sen2venus"):
    print(ds)
    for i in G:
        r = out[ds]["T1"][i]; print(f"  {i} true_med={r['true_median']:.3f} " + "  ".join(f"{k}: mae={r[k]['mae']:.3f} bias={r[k]['bias']:+.3f} rho={r[k]['spearman']:.2f}" for k in ("keep","ratio","snr")))
    print("  T1 pass:", out[ds]["T1"]["pass"])
print("T2:", out["sen2neon"]["T2"]); print("VERDICT:", out["verdict"])
