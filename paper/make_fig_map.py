"""Study-area figure (Fig. 2): Vietnamese regions with spatial blocks by split, and the SEN2NEON sites.
  python3 -I make_map_data.py && ~/.venvs/plot/bin/python make_fig_map.py
Borders: Natural Earth 1:50m admin-0 (public domain). NEON site coordinates: NEON data portal API (CHEQ, an airborne
flight box, is plotted at the co-located Steigerwaldt-Chequamegon site STEI)."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
M = HERE / "mapdata"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"hatch.linewidth": 0.6, "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial"], "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": "#6b6b6b", "xtick.color": "#6b6b6b",
                     "ytick.color": "#6b6b6b", "axes.labelcolor": "#222222", "savefig.bbox": "tight"})
INK = "#222222"
SPLIT = {"train": ("#d9d9d9", "", "training"), "val": ("#257de0", "////", "validation (confirmatory)"),
         "test": ("#f2a600", "....", "test"), "test_ood": ("#f47230", "x", "OOD test")}
NAMES = {"dakha_coffee": "(b) Dak Ha, coffee", "mekong_rice": "(c) An Giang, rice",
         "tayninh_mixed": "(d) Tay Ninh, mixed (OOD)"}
W2 = 174 / 25.4

countries = json.load(open(M / "ne_50m_admin_0_countries.geojson"))["features"]
blocks = json.load(open(M / "blocks.json"))


def draw_borders(ax, box):
    x0, x1, y0, y1 = box
    for feat in countries:
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = poly[0]
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
                continue
            ax.add_patch(Polygon(ring, closed=True, facecolor="#f4f4f4", edgecolor="#9a9a9a", lw=0.4, zorder=0))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=7, length=2)
    ax.ticklabel_format(useOffset=False, style="plain")


def main():
    fig = plt.figure(figsize=(W2, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1.0], width_ratios=[1.0, 1, 1, 1], hspace=0.28, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    draw_borders(ax, (102.0, 110.0, 8.3, 23.5))
    for reg, b in blocks["bbox"].items():
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=INK, lw=1.0))
        lab = {"dakha_coffee": "b", "mekong_rice": "c", "tayninh_mixed": "d"}[reg]
        ax.text(b[2] + 0.25, b[3] - 0.1, lab, fontsize=8, color=INK, va="top")
    ax.set_title("(a) Vietnam", fontsize=8, loc="left", color=INK)
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    for k, reg in enumerate(("dakha_coffee", "mekong_rice", "tayninh_mixed")):
        ax = fig.add_subplot(gs[0, k + 1])
        b = blocks["bbox"][reg]
        draw_borders(ax, (b[0] - 0.01, b[2] + 0.01, b[1] - 0.01, b[3] + 0.01))
        for blk in blocks["blocks"]:
            if blk["region"] != reg:
                continue
            col, hatch, _ = SPLIT[blk["split"]]
            ax.add_patch(Polygon(blk["ring"], closed=True, facecolor=col, edgecolor="white", lw=0.5, hatch=hatch,
                                 zorder=2))
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=INK, lw=0.8, zorder=3))
        ax.set_title(NAMES[reg], fontsize=8, loc="left", color=INK)
        ax.set_xticks([round(b[0] + 0.1, 1), round(b[0] + 0.2, 1)])
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="white", label=l) for c, h, l in SPLIT.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.62, 0.50), ncol=4, frameon=False, fontsize=8,
               handlelength=1.6)
    ax = fig.add_subplot(gs[1, :])
    draw_borders(ax, (-162.0, -62.0, 15.0, 66.0))
    sites = list(csv.DictReader(open(M / "neon_sites_31.csv")))
    ax.plot([float(s["lon"]) for s in sites], [float(s["lat"]) for s in sites], "o", ms=4, mfc="#257de0", mec=INK,
            mew=0.5, ls="none", zorder=3)
    ax.set_title("(e) SEN2NEON sites used (31 NEON sites, 352 tiles)", fontsize=8, loc="left", color=INK)
    ax.set_xlabel("longitude (°)")
    ax.set_ylabel("latitude (°)")
    for ext in ("pdf", "eps"):
        fig.savefig(OUT / f"Fig_map.{ext}")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
