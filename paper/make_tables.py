"""LaTeX tables for the ISPRS draft, generated from result JSON files only.  python3 -I make_tables.py"""
import json
from pathlib import Path

HB = Path(__file__).resolve().parent.parent / "results"
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)
S = json.load(open(HB / "v15" / "v15_summary.json"))["pairs"]
NAMES = {"dsen2": "DSen2", "edsr": "EDSR-G", "rcan": "RCAN-G", "B02": "DSen2", "B03": "DSen2", "B04": "DSen2"}
BAND = {"dsen2": "B8", "edsr": "B8", "rcan": "B8", "B02": "B2", "B03": "B3", "B04": "B4"}
SPLITS = [("val", "val$^{\\dagger}$"), ("test", "test"), ("test_ood", "OOD"), ("sen2neon", "SEN2NEON")]


def f2(x):
    return f"{x:.2f}"


def main_table():
    L = [r"\begin{tabular}{llllrrrrr}", r"\toprule",
         r"Network & Band & Split & $\alpha^\ast_{\rm MSE}$ [95\% CI] & $\beta_U$ & $\beta_R$ & $\Delta$HP-RMSE & $\alpha^\ast_{\rm corr}$ & $\Delta$RMSE$_{\rm full}$ \\",
         r" & & & & & & at $\alpha^\ast_{\rm MSE}$ (\%) & & at $\alpha_{\rm cal}$ (\%) \\", r"\midrule"]
    for k in ("dsen2", "edsr", "rcan", "B02", "B03", "B04"):
        for i, (s, lab) in enumerate(SPLITS):
            o = S[k][s]
            L.append(" & ".join([NAMES[k] if i == 0 else "", BAND[k] if i == 0 else "", lab,
                                 f"{o['a_mse']:.3f} [{o['a_mse_ci'][0]:.3f}, {o['a_mse_ci'][1]:.3f}]",
                                 f2(o["beta_u"]), f2(o["beta_r"]), f"{100 * o['rel_amse']:.1f}",
                                 f2(o["a_corr"]), f"{100 * o['fb_rel_cal']:.1f}"]) + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (OUT / "tab_main.tex").write_text("\n".join(L) + "\n")


def confirm_table():
    L = [r"\begin{tabular}{llrrrrl}", r"\toprule",
         r"Network & Band & $\alpha_{\rm cal}$ (test) & $\Delta$HP-RMSE at $\alpha_{\rm cal}$ (\%) & blocks better & $p_{\rm Holm}$ & V1/V2/V3 \\",
         r"\midrule"]
    for k in ("dsen2", "edsr", "rcan", "B02", "B03", "B04"):
        o = S[k]["val"]
        L.append(" & ".join([NAMES[k], BAND[k], f"{S[k]['test']['a_mse']:.3f}", f"{100 * o['rel_cal']:.1f}",
                             f"{o['n_units_better']}/{o['n_units']}", f"{o['p_v2_holm']:.3f}",
                             "/".join("pass" if o[v] else "fail" for v in ("V1", "V2", "V3"))]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_confirm.tex").write_text("\n".join(L) + "\n")


def criteria_table():
    L = [r"\begin{tabular}{lllrrrrrr}", r"\toprule",
         r"Network & Band & Split & $\alpha^\ast_{\rm MSE}$ & \multicolumn{2}{c}{$D_s$} & \multicolumn{2}{c}{$D_\rho$} & R-Q $\alpha$ \\",
         r" & & & & $\alpha$ & share & $\alpha$ & share & \\", r"\midrule"]
    for k in ("dsen2", "edsr", "rcan", "B04"):
        for i, (s, lab) in enumerate(SPLITS[1:]):
            o = S[k][s]
            # Q-based indices (D_s, R-Q) are numerically unstable on some SEN2NEON tiles (near-flat blocks,
            # |Q| >> 1 in the per-tile statistics); they are not reported there.
            q_ok = s != "sen2neon"
            L.append(" & ".join([NAMES[k] if i == 0 else "", BAND[k] if i == 0 else "", lab, f2(o["a_mse"]),
                                 f2(o["ds_alpha"]) if q_ok else "--", f"{o['ds_share']:.2f}" if q_ok else "--",
                                 f2(o["drho_alpha"]), f"{o['drho_share']:.2f}",
                                 f2(o["rq_alpha"]) if q_ok else "--"]) + r" \\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (OUT / "tab_criteria.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main_table()
    confirm_table()
    criteria_table()
    print(sorted(p.name for p in OUT.glob("*.tex")))
