"""
Grafiken_Data, SPT figure 7 (user, 2026-12-09): D_eff/D0 against particle diameter. Measured points for 35 and 50 nm,
the sizes that were not observed in the hydrogel marked "not observed", the Amsden model with the fitted mesh size xi
(r_f = 5 nm, user 2026-12-09) as a curve; a second version with the FRAP value (user, 2026-12-09).

E073 A (user, 2026-12-09): no value for the sizes not observed: open downward triangle at the bottom of the axis at
the DLS diameter, legend "Not observed in the hydrogel". x axis (user, 2026-12-09): linear, 0 to 250 nm, evenly
spaced ticks, no ticks at the particle diameters (the diameters are DLS values with decimals, not the labels). The
diameters 560 and 1370 nm (nominal 500 and 1000 nm) lie beyond the axis; they are named in the legend and listed in
the data table with shown = False.

Consumer stage: reads only 00_Daten_pkl/spt_amsden_daten.pkl, spt_daten.pkl and frap_daten.pkl (daten_pickeln.py).
Points: D_eff/D0 of the fit "MSD" 4 D tau^n (V1, E047), D0 from DLS, error = propagated error, x = DLS z-average
diameter (the input of MSD_Deff_over_D0_vs_Size_20mg_Amsden.py). Fit: the functions of that script are imported, not
copied (Amsden 2022 eq 3, weighted least squares with absolute sigma, r_f = FIBRIL_DIAMETER_NM / 2 = 5 nm, +-1 sigma
band, E036 A, E037). The sizes not observed do not enter any fit.
Version with logarithmic x axis (user, 2026-12-10: "mit der X-Achse im Logarithmus darstellen und diesmal dann alle
Partikelgrößen anzeigen"): SPT points, Amsden fit of the SPT points and every size not observed (100, 240, 560,
1370 nm), x from XLIM_LOG_NM, decade ticks 10, 100, 1000 with minor ticks at 2-9 (no ticks at the particle diameters,
as on the linear axis); y and everything else as the linear version without FRAP.
Version with FRAP: the FRAP point and the joint fit SPT + FRAP exactly as abb_amsden_spt_frap.py (functions imported):
150 kDa FITC-dextran, 25 mg/mL, D_eff/D0 = Kang et al. 2012 (E063 B), x = 17 nm (E066 A), error bar and sigma in the
fit = SD of the QC-passed measurements (E069 B). FRAP marker in the green of the FRAP figures (abb_frap2_deff_d0.COLOR).
The synthetic check of abb_amsden_spt_frap.py runs before the fits.
Writes to 15_SPT_Groessenabhaengigkeit: abb_spt7_deff_d0_groesse.pdf, abb_spt7_deff_d0_groesse_mit_frap.pdf and
abb_spt7_deff_d0_groesse_log.pdf (narrow), _daten.csv (points, also the sizes not observed), _fits.csv,
_plotdaten_modell.csv (curves and bands of the two linear versions), _plotdaten_modell_log.csv (curve and band of the
log version), .json, _exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S
from hydro_analysis.grafiken_data import abb_amsden_spt_frap as AF
from hydro_analysis.grafiken_data.abb_frap2_deff_d0 import COLOR as FRAP_COLOR
from hydro_analysis.grafiken_data.abb_frap2_deff_d0 import FRAP_D_COLUMN, deff_d0
from hydro_analysis.MSD_Trackmate import MSD_Deff_over_D0_vs_Size_20mg_Amsden as A
from hydro_analysis.MSD_Trackmate.Validation_Claude.Correlations import SIZE_COLORS

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt7_deff_d0_groesse"
NOT_OBSERVED = (100.0, 200.0, 500.0, 1000.0)  # nominal sizes not observed in the hydrogel (user, 2026-12-09)
XLIM_NM = (0.0, 250.0)                        # user, 2026-12-09
X_MAJOR_NM, X_MINOR_NM = 50.0, 25.0           # evenly spaced ticks (user, 2026-12-09); spacing set by Claude
XLIM_LOG_NM = (10.0, 2000.0)                  # set by Claude: contains every DLS diameter (35-1370 nm)
YLIM = (0.0, 1.1)
MARKER_Y = 0.03                               # E073 A: triangle at the bottom of the axis, no value
N_CURVE = 500


def plot(path, spt, data, res_spt, frap=None, sigma_frap=None, res_joint=None, log_x: bool = False) -> pd.DataFrame:
    xlim = XLIM_LOG_NM if log_x else XLIM_NM
    x = np.logspace(*np.log10(xlim), N_CURVE) if log_x else np.linspace(*xlim, N_CURVE)
    curves = {"diameter_nm": x}
    w = C.WIDTH_IN["narrow"]
    beyond = [s for s in NOT_OBSERVED if not xlim[0] <= data["dls"]["diameter_nm"][s] <= xlim[1]]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        ax.axhline(1.0, color="black", lw=1.2, ls=S.DASH_THEORY, zorder=2)
        fits = [("spt", res_spt, A.COLOR_BAND, A.COLOR_FIT)]
        if res_joint is not None:
            fits.append(("joint", res_joint, *AF.COLOR_JOINT))
        for key, res, band, line in fits:
            lo, hi = A.band_curves(res, x / 2)
            y = A.amsden_ratio(x / 2, res["xi_nm"], res["r_f_nm"])
            ax.fill_between(x, lo, hi, color=band, alpha=A.BAND_ALPHA, lw=0, zorder=1)
            ax.plot(x, y, color=line, lw=1.5, zorder=3)
            curves.update({f"amsden_{key}": y, f"band_{key}_low": lo, f"band_{key}_high": hi})
        for row in spt.itertuples():
            dark = SIZE_COLORS[row.nominal_size_nm][1]
            ax.errorbar([row.dls_diameter_nm], [row.deff_over_d0], yerr=[row.deff_over_d0_err], fmt="o", ms=4,
                        mfc=dark, mec=dark, mew=0.6, ecolor=dark, ls="none", zorder=5, **C.ERR_KW)
        for size in NOT_OBSERVED:
            d = data["dls"]["diameter_nm"][size]
            if xlim[0] <= d <= xlim[1]:
                ax.plot([d], [MARKER_Y], "v", ms=5, mfc="white", mec=SIZE_COLORS[size][1], mew=0.8, zorder=5,
                        clip_on=False)
        if frap is not None:
            ax.errorbar([2 * AF.FRAP_R_S_NM], [frap["mean"]], yerr=[sigma_frap], fmt="s", ms=4, mfc=FRAP_COLOR[0],
                        mec=FRAP_COLOR[1], mew=0.6, ecolor=FRAP_COLOR[1], ls="none", zorder=6, **C.ERR_KW)
        if log_x:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.xaxis.set_major_locator(MultipleLocator(X_MAJOR_NM))
            ax.xaxis.set_minor_locator(MultipleLocator(X_MINOR_NM))
        ax.set_xlim(*xlim)
        ax.set_ylim(*YLIM)
        ax.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax.set_xlabel(r"Particle diameter $d$ (nm)")
        ax.set_ylabel(r"Normalised diffusion $D_\mathrm{eff}/D_0$")
        also = " and ".join(f"{data['dls']['labels'][s]}" for s in beyond)
        handles = [
            Line2D([], [], color="black", lw=1.2, ls=S.DASH_THEORY, label=r"Unobstructed diffusion ($D_\mathrm{eff}/D_0$ = 1)"),
            Line2D([], [], marker="o", ls="none", mfc="0.3", mec="0.3", ms=4, label=r"SPT, hydrogel 20 mg mL$^{-1}$"),
            Line2D([], [], marker="v", ls="none", mfc="white", mec="0.3", ms=5,
                   label="Not observed in the hydrogel" + (f" (also {also} nm)" if also else "")),
        ]
        if frap is not None:
            handles.append(Line2D([], [], marker="s", ls="none", mfc=FRAP_COLOR[0], mec=FRAP_COLOR[1], ms=4,
                                  label=r"FRAP dextran, hydrogel 25 mg mL$^{-1}$ (SD)"))
        handles.append(Line2D([], [], color=A.COLOR_FIT, lw=1.5,
                              label=rf"Amsden fit SPT ($\xi$ = {res_spt['xi_nm']:.1f} nm)"))
        if res_joint is not None:
            handles.append(Line2D([], [], color=AF.COLOR_JOINT[1], lw=1.5,
                                  label=rf"Amsden fit SPT + FRAP ($\xi$ = {res_joint['xi_nm']:.1f} nm)"))
        handles.append(Patch(facecolor="0.6" if res_joint is not None else A.COLOR_BAND, alpha=A.BAND_ALPHA, lw=0,
                             label=rf"$\pm$1$\sigma$, $r_f$ = {res_spt['r_f_nm']:g} nm"))
        ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.93))
        C.save_plot(fig, path)
        plt.close(fig)
    return pd.DataFrame(curves)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if A.R_F_MODE != "fixed" or A.FIBRIL_DIAMETER_NM != 10:
        raise ValueError("MSD_Deff_over_D0_vs_Size_20mg_Amsden: r_f must be fixed at 5 nm (user, 2026-12-09)")
    if AF.FRAP_SIGMA != "sd":
        raise ValueError("abb_amsden_spt_frap.FRAP_SIGMA must be 'sd' (E069 B)")
    spt = C.load_pkl("spt_amsden")["ratios"]
    data = C.load_pkl("spt")
    frap, _, frap_excl = deff_d0(C.load_pkl("frap")["measurements"], FRAP_D_COLUMN)
    r_f = A.FIBRIL_DIAMETER_NM / 2.0
    x_check = np.append(spt["dls_diameter_nm"].to_numpy() / 2, AF.FRAP_R_S_NM)
    rel = np.append(spt["deff_over_d0_err"] / spt["deff_over_d0"], frap["sd"] / frap["mean"])
    check = AF.synthetic_check(x_check, rel, r_f)
    print("Synthetic check (noise-free, real x positions, r_f fixed):\n" + check.to_string(index=False))
    s = AF.frap_sigma(frap, AF.FRAP_SIGMA)
    res = AF.fits(spt, frap, s)

    out = C.folder("spt_size")
    m1 = plot(out / STEM, spt, data, res["spt"])
    m2 = plot(out / f"{STEM}_mit_frap", spt, data, res["spt"], frap, s, res["joint"])
    model = m1.merge(m2, on="diameter_nm", suffixes=("", "_mit_frap"))
    C.write_csv(model, out / f"{STEM}_plotdaten_modell")
    C.write_csv(plot(out / f"{STEM}_log", spt, data, res["spt"], log_x=True), out / f"{STEM}_plotdaten_modell_log")

    rows = [{"method": "SPT", "nominal_size_nm": r.nominal_size_nm, "label_dls_nm": data["dls"]["labels"][r.nominal_size_nm],
             "diameter_nm": r.dls_diameter_nm, "deff_over_d0": r.deff_over_d0, "deff_over_d0_err": r.deff_over_d0_err,
             "observed": True, "shown": True, "in_fit": True} for r in spt.itertuples()]
    rows += [{"method": "SPT", "nominal_size_nm": sz, "label_dls_nm": data["dls"]["labels"][sz],
              "diameter_nm": data["dls"]["diameter_nm"][sz], "deff_over_d0": np.nan, "deff_over_d0_err": np.nan,
              "observed": False, "shown": bool(data["dls"]["diameter_nm"][sz] <= XLIM_NM[1]), "in_fit": False}
             for sz in NOT_OBSERVED]
    rows.append({"method": "FRAP (Kang 2012), version mit_frap only", "nominal_size_nm": np.nan, "label_dls_nm": np.nan,
                 "diameter_nm": 2 * AF.FRAP_R_S_NM, "deff_over_d0": frap["mean"], "deff_over_d0_err": s,
                 "observed": True, "shown": True, "in_fit": True})
    points = pd.DataFrame(rows)
    C.write_data(points, out / f"{STEM}_daten", "SPT figure 7: D_eff/D0 against particle diameter",
                 notes=("Not observed (E073 A): no value, triangle at the bottom of the axis; diameters beyond 250 nm "
                        "not shown on the linear axis (shown = False), all shown in the version _log. FRAP: SD as error bar and sigma (E069 B), only in the version "
                        "mit_frap.",))
    fit_rows = pd.DataFrame([{"fit": k, "points": "SPT" if k == "spt" else "SPT + FRAP", "xi_nm": r["xi_nm"],
                              "xi_err_nm": r["xi_err_nm"], "r_f_nm": r["r_f_nm"], "chi2": r["chi2"], "dof": r["dof"],
                              "chi2_red": r["chi2_red"]} for k, r in (("spt", res["spt"]), ("joint", res["joint"]))])
    C.write_data(fit_rows, out / f"{STEM}_fits", "SPT figure 7: Amsden fits (Amsden 2022 eq 3, r_f fixed)")
    excl = [dict(file=f"{data['dls']['labels'][sz]} nm (nominal {sz:g} nm)", step="x axis 0-250 nm (user)",
                 parameter="XLIM_NM", n_before=1, n_after=0, reason="not observed in the hydrogel; diameter beyond the "
                 "linear axis, named in the legend; shown in the version _log") for sz in NOT_OBSERVED if data["dls"]["diameter_nm"][sz] > XLIM_NM[1]]
    C.write_exclusions(excl + frap_excl, out / f"{STEM}_exclusions",
                       "SPT figure 7: sizes not drawn and FRAP measurements not used")
    C.sidecar(out / STEM, {"sources": [str(C.PKL["spt_amsden"]), str(C.PKL["spt"]), str(C.PKL["frap"])],
                           "decision": "E073 A (user, 2026-12-09)", "xlim_nm": XLIM_NM, "xlim_log_nm": XLIM_LOG_NM, "frap": frap,
                           "fits": fit_rows.to_dict("records"), "synthetic_check": check.to_dict("records")})
    print(fit_rows.to_string(index=False))


if __name__ == "__main__":
    main()
