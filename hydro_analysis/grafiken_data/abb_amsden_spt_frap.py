"""
Grafiken_Data, Amsden figure with SPT and FRAP (user, 2026-12-08: "beim Amsden Fit in die Grafik einmal den Fit an den
SPT Daten und den Fit mit dem FRAP zusammen aufzeigen"). D_eff/D0 against particle size with two Amsden fits in one
figure: the fit to the SPT points alone (as MSD_Deff_over_D0_vs_Size_20mg_Amsden.py) and the fit to the SPT points
together with the FRAP point.

Sigma of the FRAP value in the weighted fit (FRAP_SIGMA): standard deviation of the QC-passed hydrogel measurements
(user, 2026-12-08, E069 B); the FRAP error bar in the figure is the same SD. If FRAP_SIGMA is set to None, main()
writes one preview per option into Grafiken_Data/_scratch and nothing into 08_Amsden_SPT_FRAP.

Consumer stage: reads 00_Daten_pkl/spt_amsden_daten.pkl and 00_Daten_pkl/frap_daten.pkl (daten_pickeln.py).
  SPT: D_eff/D0 of the 20 mg/mL hydrogel per size, fit "MSD" 4 D tau^n (V1, E047), x = DLS z-average diameter, error bar and
       sigma = propagated D_eff/D0 error, exactly the input of MSD_Deff_over_D0_vs_Size_20mg_Amsden.py.
  FRAP: 150 kDa FITC-dextran at 25 mg/mL, D_eff/D0 = Kang et al. 2012 (E063 B), mean over the 11 QC-passed hydrogel
       measurements, D0 = buffer (abb_frap2_deff_d0.deff_d0, the same numbers as FRAP figure 2); r_s = 8.5 nm, x = 17 nm
       (user, 2026-12-08, E066 A). No conversion between 25 and 20 mg/mL (E064).
  Model and fit: the functions of MSD_Deff_over_D0_vs_Size_20mg_Amsden.py are imported, not copied: Amsden 2022 eq 3,
       weighted least squares with absolute sigma, r_f fixed at FIBRIL_DIAMETER_NM / 2 of that script (10 nm -> 5 nm
       today), +-1 sigma band (E036 A).
Before the real fit, synthetic_check() fits model values with known xi at the real x positions and reports recovered
against true xi; synthetic values are never plotted or saved.
Writes to 08_Amsden_SPT_FRAP: abb_amsden_spt_frap.pdf (narrow), abb_amsden_spt_frap_daten.csv
(the points), abb_amsden_spt_frap_fits.csv (both fits), abb_amsden_spt_frap_plotdaten_modell.csv (model curves
and bands as drawn, user 2026-12-09), abb_amsden_spt_frap.json and _exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data.abb_frap2_deff_d0 import COLOR as FRAP_COLOR
from hydro_analysis.grafiken_data.abb_frap2_deff_d0 import FRAP_D_COLUMN, deff_d0
from hydro_analysis.MSD_Trackmate import MSD_Deff_over_D0_vs_Size_20mg_Amsden as A
from hydro_analysis.MSD_Trackmate.MSD_per_file_publication import _DASH_THEORY
from hydro_analysis.MSD_Trackmate.Validation_Claude.Correlations import SIZE_COLORS

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_amsden_spt_frap"
FRAP_SIGMA = "sd"                 # decided by user, 2026-12-08 (E069 B): SD of the QC-passed hydrogel measurements
FRAP_R_S_NM = 8.5                 # decided by user, 2026-12-08 (E066 A): R_h of 150 kDa FITC-dextran
FRAP_MARKER_COLOR = FRAP_COLOR     # user, 2026-12-10: FRAP points green, as abb_frap2_deff_d0.COLOR (face, edge)
COLOR_JOINT = ("#3B8C8C", "#2A6666")   # style guide section 11, category A (band base, line dark)
SYNTH_XI_NM = 22.0                # synthetic check only


def frap_sigma(summary: dict, key: str) -> float:
    return {"ci_half": summary["ci_half"], "sd": summary["sd"], "sem": summary["sd"] / np.sqrt(summary["n"])}[key]


def synthetic_check(r_s: np.ndarray, rel_err: np.ndarray, r_f: float) -> pd.DataFrame:
    """Noise-free model values at the real x positions; the fit must return the true xi."""
    y = A.amsden_ratio(r_s, SYNTH_XI_NM, r_f)
    res = A.fit_amsden(r_s, y, rel_err * y, mode="fixed")
    df = pd.DataFrame([{"xi_true_nm": SYNTH_XI_NM, "xi_recovered_nm": res["xi_nm"], "chi2": res["chi2"]}])
    if abs(res["xi_nm"] - SYNTH_XI_NM) > 1e-6:
        raise AssertionError(f"Synthetic check failed:\n{df}")
    return df


def fits(spt: pd.DataFrame, frap: dict, sigma_frap: float) -> dict:
    r_spt = spt["dls_diameter_nm"].to_numpy() / 2
    y_spt, e_spt = spt["deff_over_d0"].to_numpy(), spt["deff_over_d0_err"].to_numpy()
    r_all = np.append(r_spt, FRAP_R_S_NM)
    y_all, e_all = np.append(y_spt, frap["mean"]), np.append(e_spt, sigma_frap)
    return {"spt": A.fit_amsden(r_spt, y_spt, e_spt, mode="fixed"),
            "joint": A.fit_amsden(r_all, y_all, e_all, mode="fixed"), "r_all": r_all, "y_all": y_all, "e_all": e_all}


def plot(spt: pd.DataFrame, frap: dict, sigma_frap: float, res: dict, path, sigma_label: str) -> pd.DataFrame:
    """Draws the figure; returns the plotted model curves and bands (diameter in nm)."""
    x_line = np.linspace(A.X_MIN, A.X_MAX, A.N_CURVE_POINTS)
    curves = {"diameter_nm": x_line}
    with C.style():
        fig, ax = plt.subplots(figsize=(C.WIDTH_IN["narrow"], C.WIDTH_IN["narrow"] / C.RATIO))
        ax.axhline(1.0, color=A.COLOR_THEORY, lw=1.2, ls=_DASH_THEORY, zorder=3)
        for key, (band, line) in (("spt", (A.COLOR_BAND, A.COLOR_FIT)), ("joint", COLOR_JOINT)):
            r = res[key]
            lo, hi = A.band_curves(r, x_line / 2)
            ax.fill_between(x_line, lo, hi, color=band, alpha=A.BAND_ALPHA, lw=0, zorder=1)
            y = A.amsden_ratio(x_line / 2, r["xi_nm"], r["r_f_nm"])
            ax.plot(x_line, y, color=line, lw=1.5, zorder=4)
            curves.update({f"amsden_{key}": y, f"band_{key}_low": lo, f"band_{key}_high": hi})
        for row in spt.itertuples():
            dark = SIZE_COLORS[row.nominal_size_nm][1]
            ax.errorbar([row.dls_diameter_nm], [row.deff_over_d0], yerr=[row.deff_over_d0_err], fmt="o", ms=4,
                        mfc=dark, mec=dark, mew=0.6, ecolor=dark, ls="none", zorder=6, **C.ERR_KW)
        ax.errorbar([2 * FRAP_R_S_NM], [frap["mean"]], yerr=[sigma_frap], fmt="s", ms=4, mfc=FRAP_MARKER_COLOR[0],
                    mec=FRAP_MARKER_COLOR[1], mew=0.6, ecolor=FRAP_MARKER_COLOR[1], ls="none", zorder=6, **C.ERR_KW)
        ax.set_xlim(A.X_MIN, A.X_MAX)
        ax.set_ylim(A.Y_MIN, A.Y_MAX)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_minor_locator(MultipleLocator(10))
        ax.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax.set_xlabel(r"Particle diameter $d$ (nm)")
        ax.set_ylabel(r"Normalised diffusion $D_\mathrm{eff}/D_0$")
        rs, rj = res["spt"], res["joint"]
        ax.legend(handles=[
            Line2D([], [], color=A.COLOR_THEORY, lw=1.2, ls=_DASH_THEORY, label="Unobstructed diffusion ($D_\\mathrm{eff}/D_0$ = 1)"),
            Line2D([], [], marker="o", ls="none", mfc="0.3", mec="0.3", ms=4, label=r"SPT, hydrogel 20 mg mL$^{-1}$"),
            Line2D([], [], marker="s", ls="none", mfc=FRAP_MARKER_COLOR[0], mec=FRAP_MARKER_COLOR[1], ms=4,
                   label=rf"FRAP dextran, hydrogel 25 mg mL$^{{-1}}$ ({sigma_label})"),
            Line2D([], [], color=A.COLOR_FIT, lw=1.5, label=rf"Amsden fit SPT ($\xi$ = {rs['xi_nm']:.1f} nm)"),
            Line2D([], [], color=COLOR_JOINT[1], lw=1.5, label=rf"Amsden fit SPT + FRAP ($\xi$ = {rj['xi_nm']:.1f} nm)"),
            Patch(facecolor="0.6", alpha=A.BAND_ALPHA, lw=0, label=rf"$\pm$1$\sigma$, $r_f$ = {rs['r_f_nm']:g} nm"),
        ], loc="upper right", bbox_to_anchor=(1.0, 0.92), frameon=False)
        C.save_plot(fig, path)
        plt.close(fig)
    return pd.DataFrame(curves)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if A.R_F_MODE != "fixed":
        raise ValueError(f"MSD_Deff_over_D0_vs_Size_20mg_Amsden.R_F_MODE is {A.R_F_MODE!r}; this figure uses r_f fixed.")
    r_f = A.FIBRIL_DIAMETER_NM / 2.0
    spt = C.load_pkl("spt_amsden")["ratios"]
    frap, _, frap_excl = deff_d0(C.load_pkl("frap")["measurements"], FRAP_D_COLUMN)
    x_check = np.append(spt["dls_diameter_nm"].to_numpy() / 2, FRAP_R_S_NM)
    rel = np.append(spt["deff_over_d0_err"] / spt["deff_over_d0"], frap["ci_half"] / frap["mean"])
    check = synthetic_check(x_check, rel, r_f)
    print("Synthetic check (noise-free, real x positions, r_f fixed):\n" + check.to_string(index=False))

    labels = {"ci_half": "95 % CI", "sd": "SD", "sem": "SEM"}
    if FRAP_SIGMA is None:
        scratch = C.SAVE_ROOT / "_scratch"
        for key in labels:
            s = frap_sigma(frap, key)
            res = fits(spt, frap, s)
            plot(spt, frap, s, res, scratch / f"{STEM}_preview_frap_{key}", labels[key])
            print(f"  preview sigma_FRAP = {key} ({s:.4f}): SPT xi = {res['spt']['xi_nm']:.2f} +- "
                  f"{res['spt']['xi_err_nm']:.2f} nm (chi2 {res['spt']['chi2']:.2f}); SPT + FRAP xi = "
                  f"{res['joint']['xi_nm']:.2f} +- {res['joint']['xi_err_nm']:.2f} nm (chi2 {res['joint']['chi2']:.2f}, "
                  f"dof {res['joint']['dof']})")
        raise RuntimeError("Final figure not drawn: FRAP_SIGMA is the open decision E069 in ENTSCHEIDUNGEN.md; "
                           "previews are in Grafiken_Data/_scratch.")

    s = frap_sigma(frap, FRAP_SIGMA)
    res = fits(spt, frap, s)
    out = C.folder("amsden")
    model = plot(spt, frap, s, res, out / STEM, labels[FRAP_SIGMA])
    C.write_csv(model, out / f"{STEM}_plotdaten_modell")
    points = pd.concat([spt.assign(method="SPT", concentration_mg_ml=20.0, r_s_nm=spt["dls_diameter_nm"] / 2),
                        pd.DataFrame([{"method": "FRAP (Kang 2012)", "concentration_mg_ml": 25.0, "r_s_nm": FRAP_R_S_NM,
                                       "dls_diameter_nm": 2 * FRAP_R_S_NM, "deff_over_d0": frap["mean"],
                                       "deff_over_d0_err": s, "n_files": frap["n"]}])], ignore_index=True)
    C.write_data(points, out / f"{STEM}_daten", "Amsden figure: D_eff/D0 points and the sigma used in the fits",
                 notes=(f"FRAP sigma = {FRAP_SIGMA} ({labels[FRAP_SIGMA]}); SPT sigma = propagated error.",))
    fit_rows = pd.DataFrame([{"fit": k, "points": "SPT" if k == "spt" else "SPT + FRAP", "xi_nm": r["xi_nm"],
                              "xi_err_nm": r["xi_err_nm"], "r_f_nm": r["r_f_nm"], "chi2": r["chi2"], "dof": r["dof"],
                              "chi2_red": r["chi2_red"]} for k, r in (("spt", res["spt"]), ("joint", res["joint"]))])
    C.write_data(fit_rows, out / f"{STEM}_fits", "Amsden fits (Amsden 2022 eq 3, r_f fixed, weighted, absolute sigma)")
    C.write_exclusions(frap_excl, out / f"{STEM}_exclusions", "Amsden figure: FRAP measurements not used")
    C.sidecar(out / STEM, {"sources": [str(C.PKL["spt_amsden"]), str(C.PKL["frap"])], "frap_sigma": FRAP_SIGMA,
                           "frap": frap, "fits": fit_rows.to_dict("records"), "synthetic_check": check.to_dict("records")})


if __name__ == "__main__":
    main()
