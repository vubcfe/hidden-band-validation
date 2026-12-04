"""Visual example (Fig. 6): DSen2 with B8 hidden, seed 0, one OOD tile chosen by a rule fixed beforehand
(PREREG_PILOT.md, "Hình minh họa"): the tile whose HP-RMSE change at alpha_cal is closest to the median over OOD tiles.
  step 1 (compute, CPU):  nice taskset -c 24-27 python3 -I make_fig_example.py compute <B08 seed-0 checkpoint last.pt>
  step 2 (plot):          ~/.venvs/plot/bin/python make_fig_example.py plot"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HB = HERE.parent / "hbv"
NPZ = HERE / "data" / "example_tile.npz"
A_CAL = 0.7926          # DSen2-B8 HP-MSE optimum on test (v15_summary.json, pairs/dsen2/test/a_mse)
CROP = 96


def compute():
    import h5py
    import pandas as pd
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(HB))
    import hb
    d = pd.read_csv(HERE.parent / "results" / "v15" / "v15_B08_s0.csv", dtype={"key": str})
    d = d[d.split == "test_ood"].reset_index(drop=True)
    n = d.n
    c = dict(uu=d.suu - d.su ** 2 / n, rr=d.srr - d.sr ** 2 / n, ff=d.sff - d.sf ** 2 / n, ur=d.sur - d.su * d.sr / n,
             uf=d.suf - d.su * d.sf / n, rf=d.srf - d.sr * d.sf / n)

    def mse(a):
        return c["ff"] - 2 * (c["uf"] + a * c["rf"]) + c["uu"] + 2 * a * c["ur"] + a * a * c["rr"]

    rel = np.sqrt(mse(A_CAL) / mse(1.0)) - 1
    med = float(np.median(rel))
    j = int(np.argmin(np.abs(rel - med).values))
    key = int(d.key[j])
    print(f"median rel change {100 * med:.2f} %, chosen tile key {key} ({100 * rel[j]:.2f} %), unit {d.unit[j]}, "
          f"rel range {100 * rel.min():.1f}..{100 * rel.max():.1f} %")
    s = torch.load(Path(sys.argv[2]), map_location="cpu", weights_only=False)
    h, o = hb.split_bands(s["hide"])
    model = hb.build(s.get("arch", "dsen2"), len(o)).eval()
    model.load_state_dict(s["model"])
    with h5py.File(HB / "data_cache" / "hb_data.h5", "r") as f:
        g10 = f["test_ood/g10"][key].astype(np.float32) / hb.SCALE
        v20 = ~np.isin(f["test_ood/scl"][key], hb.SCL_INVALID)
    v10 = np.repeat(np.repeat(v20, 2, 0), 2, 1)
    g = torch.from_numpy(np.ascontiguousarray(hb._fill(g10, v10)))
    h20 = hb.D_h(g[[h]][None])
    with torch.no_grad():
        pred = model(h20, g[o][None]).float()
    u = hb.upsample(h20)
    U, R, T = u[0, 0].double().numpy(), (pred - u)[0, 0].double().numpy(), g[h].double().numpy()
    np.savez(NPZ, U=U, R=R, T=T, h20=h20[0, 0].numpy(), valid=v10, key=key, unit=str(d.unit[j]), rel=float(rel[j]),
             med=med)
    print("saved", NPZ)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial"], "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight"})
    z = np.load(NPZ)
    U, R, T, h20, v = z["U"], z["R"], z["T"], z["h20"], z["valid"]
    H, W = T.shape
    r0, c0 = (H - CROP) // 2, (W - CROP) // 2
    sl = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))

    def hp(x):
        return x - ndimage.gaussian_filter(x, 2.0)

    y1, yc = U + R, U + A_CAL * R
    h20u = np.repeat(np.repeat(h20, 2, 0), 2, 1)
    row1 = [(h20u, "(a) input $h_{20}$ (20 m)"), (y1, "(b) output, $\\alpha=1$"),
            (yc, f"(c) output, $\\alpha_{{cal}}={A_CAL:.2f}$"), (T, "(d) truth: measured B8 (10 m)")]
    e1, ec = hp(y1) - hp(T), hp(yc) - hp(T)
    rm1, rmc = np.sqrt(np.mean(e1[sl] ** 2)), np.sqrt(np.mean(ec[sl] ** 2))
    row2 = [(hp(T), "(e) high-pass, truth"), (hp(y1), "(f) high-pass, $\\alpha=1$"),
            (e1, f"(g) HP error, $\\alpha=1$ ({1e4 * rm1:.0f})"),
            (ec, f"(h) HP error, $\\alpha_{{cal}}$ ({1e4 * rmc:.0f})")]
    fig, axs = plt.subplots(2, 4, figsize=(174 / 25.4, 3.75), gridspec_kw=dict(wspace=0.06, hspace=0.22))
    lo, hi = np.percentile(T[sl], [1, 99])
    for ax, (img, t) in zip(axs[0], row1):
        ax.imshow(img[sl], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(t, fontsize=8, loc="left")
    m = np.percentile(np.abs(hp(T)[sl]), 99)
    me = np.percentile(np.abs(e1[sl]), 99)
    for k, (ax, (img, t)) in enumerate(zip(axs[1], row2)):
        if k < 2:
            ax.imshow(img[sl], cmap="gray", vmin=-m, vmax=m, interpolation="nearest")
        else:
            im = ax.imshow(img[sl], cmap="RdBu_r", vmin=-me, vmax=me, interpolation="nearest")
        ax.set_title(t, fontsize=8, loc="left")
    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    pos = axs[1, 3].get_position()
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.012, pos.height])
    tv = np.round(np.array([-1, -0.5, 0, 0.5, 1]) * me * 1e4 / 10) * 10 / 1e4
    cb = fig.colorbar(im, cax=cax, ticks=tv)
    cb.ax.set_yticklabels([f"{1e4 * t:.0f}" for t in tv], fontsize=7)
    cb.set_label("error × 10$^4$", fontsize=8)
    for ext in ("pdf", "eps"):
        fig.savefig(HERE / "figs" / f"Fig_example.{ext}", dpi=300)
    plt.close(fig)
    print(f"tile {int(z['key'])} ({z['unit']}), tile HP-RMSE change {100 * float(z['rel']):.1f} % "
          f"(median {100 * float(z['med']):.1f} %); crop RMSE x1e4: {1e4 * rm1:.1f} -> {1e4 * rmc:.1f}")


if __name__ == "__main__":
    compute() if sys.argv[1] == "compute" else plot()
