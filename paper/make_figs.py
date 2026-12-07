"""Result figures of the HBV manuscript (Figs. 3, 4, 6, 7), from the result CSV/JSON files only.
  ~/.venvs/plot/bin/python make_figs.py
Palette: default categorical slots 1-4 (validated: CVD adjacent dE >= 11.8; contrast < 3:1 for slots 2-4, so every
series also has its own marker/line style and a direct label or legend)."""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HB = Path(__file__).resolve().parent.parent / "results"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MK = ["o", "s", "^", "D"]
LS = ["-", "--", "-.", ":"]
INK, INK2 = "#222222", "#6b6b6b"
NAMES = {"dsen2": "DSen2, B8", "edsr": "EDSR-G, B8", "rcan": "RCAN-G, B8", "B04": "DSen2, B4"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
                     "legend.frameon": False, "savefig.bbox": "tight", "font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica"], "pdf.fonttype": 42, "ps.fonttype": 42,
                     "legend.fontsize": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
W2, W1 = 174 / 25.4, 84 / 25.4  # Springer double / single column width (inches)


def save(fig, name):
    for ext in ("pdf", "eps"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def load(files):
    return pd.concat([pd.read_csv(f, dtype={"key": str}).assign(seed=int(re.search(r"_s(\d+)", f).group(1)))
                      for f in files], ignore_index=True)


def centred(x, p=""):
    n = x[f"{p}n"]
    return dict(n=n.sum(), uu=(x[f"{p}suu"] - x[f"{p}su"] ** 2 / n).sum(), rr=(x[f"{p}srr"] - x[f"{p}sr"] ** 2 / n).sum(),
                ff=(x[f"{p}sff"] - x[f"{p}sf"] ** 2 / n).sum(), ur=(x[f"{p}sur"] - x[f"{p}su"] * x[f"{p}sr"] / n).sum(),
                uf=(x[f"{p}suf"] - x[f"{p}su"] * x[f"{p}sf"] / n).sum(), rf=(x[f"{p}srf"] - x[f"{p}sr"] * x[f"{p}sf"] / n).sum())


def rel_curve(c, a):
    r = np.sqrt((c["ff"] - 2 * (c["uf"] + a * c["rf"]) + c["uu"] + 2 * a * c["ur"] + a * a * c["rr"]) / c["n"])
    r1 = np.sqrt((c["ff"] - 2 * (c["uf"] + c["rf"]) + c["uu"] + 2 * c["ur"] + c["rr"]) / c["n"])
    return 100 * (r / r1 - 1)


def a_mse(c):
    return (c["rf"] - c["ur"]) / c["rr"]


def fig_alpha_curves(split="test_ood"):
    a = np.linspace(0.3, 1.3, 201)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
    for k, (name, files) in enumerate((("dsen2", "oct_dsen2"), ("edsr", "oct_edsr"), ("rcan", "oct_rcan"))):
        d = load(sorted(glob.glob(str(HB / "v13" / f"{files}_s*.csv"))))
        x = d[d.split == split]
        for ax, p in ((axs[0], ""), (axs[1], "wt_")):
            c = centred(x, p)
            ax.plot(a, rel_curve(c, a), color=C[k], ls=LS[k], label=NAMES[name])
            am = a_mse(c)
            ax.plot([am], [rel_curve(c, np.array([am]))[0]], marker=MK[k], color=C[k], ms=5, ls="none",
                    markeredgecolor="white", markeredgewidth=0.8)
    d = load(sorted(glob.glob(str(HB / "v15" / "v15_B04_s[0-9].csv"))))
    c = centred(d[d.split == split])
    axs[0].plot(a, rel_curve(c, a), color=C[3], ls=LS[3], label=NAMES["B04"])
    am = a_mse(c)
    axs[0].plot([am], [rel_curve(c, np.array([am]))[0]], marker=MK[3], color=C[3], ms=5, ls="none",
                markeredgecolor="white", markeredgewidth=0.8)
    for ax, t in zip(axs, ("(a) native octave, 20 m → 10 m", "(b) Wald octave, 40 m → 20 m")):
        ax.axvline(1.0, color=INK2, lw=0.6)
        ax.axhline(0.0, color="#d9d9d9", lw=0.6, zorder=0)
        ax.set_xlabel("residual gain α")
        ax.set_title(t, fontsize=8, color=INK, loc="left")
    axs[0].set_ylabel("HP-RMSE change vs α = 1 (%)")
    axs[0].set_ylim(-12, 12)
    h, l = axs[0].get_legend_handles_labels()
    axs[1].legend(h, l, loc="lower right", fontsize=8)
    save(fig, "Fig3")


def fig_annuli(split="test_ood"):
    s = json.load(open(HB / "v15" / "v15_summary.json"))["pairs"]
    f = (np.arange(6) + 0.5) / 6 * 0.5
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for k, name in enumerate(("dsen2", "edsr", "rcan", "B04")):
        ax.plot(f, s[name][split]["annulus_gain"], color=C[k], ls=LS[k], marker=MK[k], ms=4, label=NAMES[name])
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.set_xlabel("radial frequency (cycles per 10 m pixel)")
    ax.set_ylabel("optimal gain in annulus")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "Fig4")


def fig_sensitivity(split="test_ood"):
    s15 = json.load(open(HB / "v15" / "v15_summary.json"))["pairs"]
    fu = json.load(open(HB / "v15" / "v15_followup.json"))["mtf"]
    bd = json.load(open(HB / "v13" / "v13BD_metrics.json"))
    e1 = pd.read_csv(HB / "v15" / "e1_mtf.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7))
    ax = axs[0]
    q = e1.mtf_hat.quantile([0.25, 0.75]).values
    ax.axvspan(q[0], q[1], color="#e8e8e8", zorder=0)
    ax.text(q.mean(), 0.97, "B8A, in-sensor\nestimate (IQR)", ha="center", va="top", fontsize=8, color=INK2)
    for k, name in enumerate(("dsen2", "edsr", "rcan")):
        xs, ys = [0.29], [s15[name][split]["a_mse"]]
        for m in ("0.35", "0.39"):
            xs.append(float(m)), ys.append(fu[f"{m}/{name}/{split}"]["a_mse"])
        if name == "dsen2":
            for m, key in ((0.20, "mtf020"), (0.38, "mtf038")):
                xs.append(m), ys.append(bd[key][split]["a_mse"])
        o = np.argsort(xs)
        ax.plot(np.array(xs)[o], np.array(ys)[o], color=C[k], ls=LS[k], marker=MK[k], ms=4, label=NAMES[name])
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.axvline(0.29, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel("MTF at Nyquist of the 20 m input")
    ax.set_ylabel("α*$_{MSE}$, native octave")
    ax.set_title("(a) assumed vs true 20 m MTF", fontsize=8, color=INK, loc="left")
    ax.set_ylim(0.4, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax = axs[1]
    for k, name in enumerate(("dsen2", "edsr", "rcan")):
        o = s15[name][split]
        ax.plot([0, 0.25, 0.5], [o["a_mse"], o["sh025_a_mse"], o["sh05_a_mse"]], color=C[k], ls=LS[k], marker=MK[k],
                ms=4, label=NAMES[name])
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.set_xlabel("shift of the 10 m truth (pixels, rows and columns)")
    ax.set_title("(b) misregistered reference", fontsize=8, color=INK, loc="left")
    ax.set_ylim(0.2, 1.05)
    save(fig, "Fig7")


def fig_criteria(name="dsen2", split="test_ood"):
    ag = np.round(np.arange(0, 1.5001, 0.05), 2)
    pre = {"dsen2": "B08_s", "edsr": "B08_edsr_s", "rcan": "B08_rcan_s"}[name]
    d = load(sorted(glob.glob(str(HB / "v15" / f"v15_{pre}[0-9].csv"))))
    x = d[d.split == split]
    c = centred(x)
    panels = [("HP-RMSE vs truth (%)", rel_curve(c, ag), np.argmin, C[0]),
              ("$D_s$ (QNR)", x[[f"ds_{a:.2f}" for a in ag]].mean().values, np.argmin, C[1]),
              ("$D_\\rho$ (1 − local corr.)", x[[f"drho_{a:.2f}" for a in ag]].mean().values, np.argmin, C[2]),
              ("reprojection Q", x[[f"rq_{a:.2f}" for a in ag]].mean().values, np.argmax, C[3])]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3))
    for k, (ax, (t, y, best, col)) in enumerate(zip(axs, panels)):
        ax.plot(ag, y, color=col, ls=LS[k])
        j = int(best(y))
        ax.plot([ag[j]], [y[j]], marker=MK[k], color=col, ms=5, markeredgecolor="white", markeredgewidth=0.8)
        ax.axvline(a_mse(c), color=INK2, lw=0.6, ls=":")
        ax.set_title(t, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("α")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    fig.tight_layout(w_pad=1.2)
    save(fig, "Fig6")


if __name__ == "__main__":
    fig_alpha_curves()
    fig_annuli()
    fig_sensitivity()
    fig_criteria()
    print(sorted(p.name for p in OUT.glob("Fig*")))
