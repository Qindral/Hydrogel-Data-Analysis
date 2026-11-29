"""
Anomalous exponent n vs. particle size, 20 mg/mL eADF4(C16) hydrogel, with the quadratic obstruction model
of MSD_AnomalousExponent_SaxtonFit.py,  n(r) = 1 - c (r / xi)^2,  at a fixed mesh size xi = XI_NM
(user, 2026-11-27): one curve with c = C_FIXED (no fit) and one with c fitted (weighted least squares,
weights 1 / n_err^2, xi fixed). r = DLS diameter / 2 (core.io DLS reference, as in the Saxton script).

Consumer stage: reads cache/uncorrected_powerlaw/msd_20mg_files.pkl (per-file fits, model V1 4 D tau^n
over 6 lags, the main SPT result since E047; written by run_spt_uncorrected_powerlaw.py via
MSD_FromTrackmate_20mg.py). n per size = core.analysis.weighted_average_per_size with weight
num_tracks_fit (E002 A); its error is the weighted standard error over the files (Kish n_eff). Nothing is
refitted per file and no trajectories are pooled. Upstream steps (registry 0.2): edge-artifact removal,
10-frame filter, drift rule, one analysis per movie, fps rule.

Writes to OUTPUT_DIR (exploratory, _scratch): anomalous_exponent_quadratic_xi23.pdf with a sidecar JSON
(data, both curves, c and its standard error, chi^2). No other script reads them.
test_fit_c() checks the c fit on synthetic n values with a known c before the real data are used.
"""
from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.optimize import curve_fit

from hydro_analysis.core.analysis import weighted_average_per_size
from hydro_analysis.core.io import get_dls_labels, get_dls_reference_maps, get_dls_sizes
from hydro_analysis.MSD_Trackmate.Validation_Claude.Correlations import SIZE_COLORS

# ── Configuration ──────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
FILES_CACHE = HERE / "cache" / "uncorrected_powerlaw" / "msd_20mg_files.pkl"
STYLE_PATH = HERE.parent / "thesis.mplstyle"
OUTPUT_DIR = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data"
                  r"\_scratch\SPT\anomalous_exponent_quadratic_xi23")
WEIGHT_KEY = "num_tracks_fit"          # approved by user, 2026-10-27 (E002 A)
XI_NM = 23.0                           # decided by user, 2026-11-27
C_FIXED = 0.95                         # decided by user, 2026-11-27
C_BOUNDS = (0.0, np.inf)               # c >= 0: n <= 1; PROPOSED, not approved
FIG_SIZE = (4.72, 4.72 / 1.42)         # width class "narrow"
X_LIM = (0.0, 120.0)                   # particle diameter (nm), as X_LIM of the Saxton script
Y_LIM = (0.0, 1.05)
FIT_COLOR = "#2A4F66"                  # style guide §11, single series, dark (fit)
THEORY_DASH = (0, (4, 3))              # style guide §6


def model(r_nm, c, xi_nm=XI_NM):
    return 1.0 - c * (np.asarray(r_nm, float) / xi_nm) ** 2


def fit_c(r_nm, n, n_err) -> dict:
    """Weighted least squares for c at fixed xi; standard error from the absolute sigma."""
    popt, pcov = curve_fit(lambda r, c: model(r, c), r_nm, n, p0=[1.0], sigma=n_err, absolute_sigma=True,
                           bounds=([C_BOUNDS[0]], [C_BOUNDS[1]]))
    chi2 = float(np.sum(((n - model(r_nm, popt[0])) / n_err) ** 2))
    return {"c": float(popt[0]), "c_se": float(np.sqrt(pcov[0, 0])), "chi2": chi2, "dof": len(n) - 1}


def test_fit_c() -> dict:
    """Synthetic check: n generated with a known c at the real radii, with and without noise."""
    r = np.array([17.5, 25.0])
    true_c = 0.6
    exact = fit_c(r, model(r, true_c), np.array([0.04, 0.035]))
    rng = np.random.default_rng(20261127)
    noisy = [fit_c(r, model(r, true_c) + rng.normal(0, [0.04, 0.035]), np.array([0.04, 0.035]))["c"]
             for _ in range(2000)]
    return {"true_c": true_c, "c_noise_free": exact["c"], "c_noisy_mean": float(np.mean(noisy)),
            "c_noisy_sd": float(np.std(noisy, ddof=1)), "c_se_expected": exact["c_se"]}


def load_data():
    if not FILES_CACHE.is_file():
        raise FileNotFoundError(f"{FILES_CACHE} missing: run run_spt_uncorrected_powerlaw.py first.")
    files = pickle.loads(FILES_CACHE.read_bytes())
    avg = weighted_average_per_size(files, weight_key=WEIGHT_KEY)
    dls, labels, maps = get_dls_sizes(), get_dls_labels(), get_dls_reference_maps()
    rows = []
    for size, e in avg.items():
        if size not in dls:
            raise ValueError(f"No DLS size for nominal {size} nm.")
        if size not in maps["size_err_nm"]:
            raise ValueError(f"No DLS size error for nominal {size} nm.")
        rows.append({"nominal_nm": size, "dls_nm": float(dls[size]), "dls_err_nm": float(maps["size_err_nm"][size]),
                     "label": str(labels[size]), "n": e["fit_results_MSD"]["exponent"],
                     "n_err": e["fit_results_MSD"]["exponent_error"], "n_files": e["n_files"],
                     "n_tracks": e["n_particles_pooled"]})
    sizes = {}
    for f in files.values():
        sizes.setdefault(float(f["particle_size_nm"]), []).append(f)
    return rows, {s: len(v) for s, v in sizes.items()}


def _curve(c):
    """Model from r = 0 to its zero crossing r = xi / sqrt(c), or to the x limit."""
    r_end = min(XI_NM / np.sqrt(c) if c > 0 else np.inf, X_LIM[1] / 2)
    r = np.linspace(0.0, r_end, 300)
    return 2 * r, model(r, c)


def plot(rows, fit) -> Path:
    with plt.style.context(STYLE_PATH):
        fig, ax = plt.subplots(figsize=FIG_SIZE, layout="constrained")
        ax.axhline(1.0, color="0.65", lw=0.8, zorder=1)
        x, y = _curve(C_FIXED)
        ax.plot(x, y, color="black", lw=1.2, ls=THEORY_DASH, zorder=2,
                label=rf"$c$ = {C_FIXED:g}, $\xi$ = {XI_NM:g} nm")
        x, y = _curve(fit["c"])
        ax.plot(x, y, color=FIT_COLOR, lw=1.5, zorder=3,
                label=rf"$c$ = {fit['c']:.2f} ± {fit['c_se']:.2f} (fit), $\xi$ = {XI_NM:g} nm")
        for r in rows:
            base, dark = SIZE_COLORS[r["nominal_nm"]]
            ax.errorbar(r["dls_nm"], r["n"], xerr=r["dls_err_nm"], yerr=r["n_err"], fmt="o", ms=4, mfc=base,
                        mec=dark, mew=0.6, ecolor=dark, elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=4,
                        label=f"{r['label']} nm (N = {r['n_files']} files)")
        ax.set_xlim(*X_LIM)
        ax.set_ylim(*Y_LIM)
        ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.set_xlabel("Particle diameter $d$ (nm, DLS)")
        ax.set_ylabel("Anomalous exponent $n$")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / "anomalous_exponent_quadratic_xi23.pdf"
        fig.savefig(path, format="pdf")       # fixed size, no bbox_inches="tight"
        plt.close(fig)
    return path


def main():
    test = test_fit_c()
    print(f"Synthetic check: true c = {test['true_c']}, noise-free fit {test['c_noise_free']:.4f}, "
          f"noisy mean {test['c_noisy_mean']:.4f} +- {test['c_noisy_sd']:.4f} (expected SE {test['c_se_expected']:.4f})")
    rows, files_per_size = load_data()
    r_nm = np.array([r["dls_nm"] / 2 for r in rows])
    n = np.array([r["n"] for r in rows])
    n_err = np.array([r["n_err"] for r in rows])
    fit = fit_c(r_nm, n, n_err)
    chi2_fixed = float(np.sum(((n - model(r_nm, C_FIXED)) / n_err) ** 2))
    for r in rows:
        print(f"{r['label']} nm (nominal {r['nominal_nm']:g}): n = {r['n']:.3f} +- {r['n_err']:.3f}, "
              f"{r['n_files']} of {files_per_size[r['nominal_nm']]} files, {r['n_tracks']} tracks")
    print(f"c fixed {C_FIXED}: chi2 = {chi2_fixed:.2f} (2 points); zero crossing d = {2 * XI_NM / np.sqrt(C_FIXED):.1f} nm")
    print(f"c free: c = {fit['c']:.3f} +- {fit['c_se']:.3f}, chi2 = {fit['chi2']:.2f} (dof {fit['dof']}); "
          f"zero crossing d = {2 * XI_NM / np.sqrt(fit['c']):.1f} nm")
    path = plot(rows, fit)
    path.with_suffix(".json").write_text(json.dumps({
        "figure": path.name, "created": f"{datetime.now():%Y-%m-%d %H:%M}", "cache": str(FILES_CACHE),
        "model": "n = 1 - c (r / xi)^2, r = DLS diameter / 2", "xi_nm": XI_NM,
        "c_fixed": {"c": C_FIXED, "chi2": chi2_fixed, "zero_crossing_diameter_nm": 2 * XI_NM / np.sqrt(C_FIXED)},
        "c_free": {**fit, "zero_crossing_diameter_nm": 2 * XI_NM / np.sqrt(fit["c"])},
        "data": rows, "weight": WEIGHT_KEY, "synthetic_check": test}, indent=2, default=float), encoding="utf-8")
    print(f"Written: {path}")


if __name__ == "__main__":
    main()
