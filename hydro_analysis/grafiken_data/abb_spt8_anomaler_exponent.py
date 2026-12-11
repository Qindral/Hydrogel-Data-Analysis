"""
Grafiken_Data, SPT figure 8 (user, 2026-12-10): the anomalous exponent n of buffer and hydrogel (20 mg/mL) compared,
three figures:
  _filme       n per film, buffer against hydrogel, 35 and 50 nm (DLS labels), fit "MSD" (V1); unweighted box, whiskers
               1.5 IQR, every film drawn as a point at the exact x position (no jitter), as abb_spt6 panel B;
  _msd         n against particle diameter, weighted mean per size of the fit "MSD" (V1), buffer and hydrogel, with the
               fit n = 1 - c (r / xi)^2 to the hydrogel values;
  _msd_locerr  the same with the fit "MSD + loc. error" (V3, appendix, E068; buffer E072 A).
Fit function (user, 2026-12-10): n = 1 - c (r / xi)^2, xi = XI_NM = 22 nm fixed (Amsden xi of the SPT chapter, r_f = 5 nm),
r = DLS diameter / 2, c fitted by weighted least squares (sigma = error of the weighted mean n, absolute), only to the
hydrogel points; c with its standard error is the final characteristic value (_fit.csv). The user's message wrote
"1 - c (xi / r)"; asked, the user chose the quadratic form (r / xi)^2 (2026-12-10), the model of
MSD_AnomalousExponent_Quadratic_FixedXi.py.
Axes of _msd and _msd_locerr (user, 2026-12-10): x 0-100 nm, y 0-1, only 35 and 50 nm. Points with n > 1 (buffer) are
drawn over the upper edge of the axis (clip_on = False) and counted in the JSON; the fit curve ends at the axis.
The y axis of _filme (0 to Y_FILMS_MAX) is set by Claude so that every film is visible.

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt): "files" (per-film n_v1, n_v3) and
"size_results" (per-size mean weighted by num_tracks_fit, E002 A, error = weighted standard error over the films).
Nothing is refitted per film. test_fit_c() checks the c fit on synthetic n with a known c before the real data are used.
Writes to 16_SPT_Anomaler_Exponent: abb_spt8_anomaler_exponent_filme.pdf, _msd.pdf, _msd_locerr.pdf (narrow),
_daten.csv (weighted mean n per size, medium and fit), _fit.csv (c, its standard error, chi^2, zero crossing),
_plotdaten_filme.csv, _plotdaten_modell.csv, _test.csv (synthetic check), .json, _exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from scipy.optimize import curve_fit

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt8_anomaler_exponent"
XI_NM = 22.0                       # decided by user, 2026-12-10 (Amsden xi of the SPT chapter)
XLIM_NM = (0.0, 100.0)             # decided by user, 2026-12-10
YLIM = (0.0, 1.2)                  # decided by user, 2026-12-10
X_MAJOR_NM, X_MINOR_NM = 20.0, 10.0   # set by Claude
Y_FILMS_MAX = 1.3                  # set by Claude: highest film n (V1) is 1.24
FITS = ("v1", "v3")
POINT_ALPHA = 0.7                  # style guide: overlapping points alpha 0.5-0.7 (buffer and hydrogel share the DLS x)
FIT_COLOR = "black"                # fit line; set by Claude (the points carry the size colours)
TEST_SEED = 20261210
N_CURVE = 400


def model(r_nm, c, xi_nm=XI_NM):
    return 1.0 - c * (np.asarray(r_nm, float) / xi_nm) ** 2


def fit_c(r_nm, n, n_err) -> dict:
    """Weighted least squares for c at fixed xi (absolute sigma); no bounds on c."""
    popt, pcov = curve_fit(lambda r, c: model(r, c), r_nm, n, p0=[0.5], sigma=n_err, absolute_sigma=True)
    c, c_se = float(popt[0]), float(np.sqrt(pcov[0, 0]))
    chi2 = float(np.sum(((n - model(r_nm, c)) / n_err) ** 2))
    zero = 2 * XI_NM / np.sqrt(c) if c > 0 else np.inf
    return {"c": c, "c_se": c_se, "chi2": chi2, "dof": int(len(n) - 1), "xi_nm": XI_NM,
            "zero_crossing_diameter_nm": float(zero)}


def test_fit_c(r_nm, n_err) -> pd.DataFrame:
    """Synthetic check at the real radii and errors: exact data and 2000 noisy draws with a known c."""
    rows = []
    rng = np.random.default_rng(TEST_SEED)
    for true_c in (0.1, 0.3, 0.6):
        exact = fit_c(r_nm, model(r_nm, true_c), n_err)
        noisy = np.array([fit_c(r_nm, model(r_nm, true_c) + rng.normal(0, n_err), n_err)["c"] for _ in range(2000)])
        rows.append({"true_c": true_c, "c_noise_free": exact["c"], "c_noisy_mean": float(noisy.mean()),
                     "c_noisy_sd": float(noisy.std(ddof=1)), "c_se_expected": exact["c_se"]})
    out = pd.DataFrame(rows)
    if not np.allclose(out["c_noise_free"], out["true_c"], rtol=1e-6):
        raise AssertionError(f"c fit does not recover c on exact data:\n{out}")
    return out


def size_table(data: dict) -> pd.DataFrame:
    rows = []
    for (medium, fit), res in data["size_results"].items():
        for size in S.HYDROGEL_SIZES:
            e = res[size]["fit_results_MSD"]
            rows.append({"medium": medium, "fit": S.METHOD_LABEL[fit], "fit_key": fit, "size_nominal_nm": size,
                         "label_dls_nm": data["dls"]["labels"][size], "diameter_nm": float(data["dls"]["diameter_nm"][size]),
                         "r_nm": float(data["dls"]["diameter_nm"][size]) / 2, "n": float(e["exponent"]),
                         "n_err": float(e["exponent_error"]), "n_films": int(res[size]["n_files"]),
                         "n_tracks": int(res[size]["n_particles_pooled"])})
    return pd.DataFrame(rows).sort_values(["fit_key", "medium", "size_nominal_nm"]).reset_index(drop=True)


def plot_films(path, data: dict) -> pd.DataFrame:
    f = data["files"][data["files"]["size_nominal_nm"].isin(S.HYDROGEL_SIZES)]
    w = C.WIDTH_IN["narrow"]
    rows, pos, ticks, labels = [], 0.0, [], []
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        ax.axhline(1.0, color="black", lw=1.2, ls=S.DASH_THEORY, zorder=1)
        for size in S.HYDROGEL_SIZES:
            start = pos
            for medium in S.MEDIA:
                sub = f[(f["size_nominal_nm"] == size) & (f["medium"] == medium)]
                v = sub["n_v1"].to_numpy(float)
                face, line = S.colors(medium, size)
                bp = ax.boxplot([v], positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                                medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=0.8, color=line),
                                capprops=dict(lw=0.8, color=line))
                box = bp["boxes"][0]
                box.set_facecolor(face)
                box.set_alpha(0.8)
                box.set_edgecolor(line)
                box.set_linewidth(0.8)
                if medium == "hydrogel":
                    S.hatch_patch(box, line)
                ax.plot(np.full(len(v), pos), v, "o", ms=2.5, mfc=face, mec=line, mew=0.6, alpha=0.7, ls="none", zorder=3)
                rows += [{"size_dls_nm": data["dls"]["labels"][size], "medium": medium, "file": r.file, "x": pos,
                          "n": r.n_v1, "n_err": r.n_v1_err, "num_tracks_fit": r.num_tracks_fit} for r in sub.itertuples()]
                ticks.append(pos)
                labels.append({"buffer": "Buffer", "hydrogel": "Hydrogel"}[medium])
                pos += 1
            ax.text((start + pos - 1) / 2, 0.98, S.size_label(data, size), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8)
            if size != S.HYDROGEL_SIZES[-1]:
                ax.axvline(pos - 0.25, color="0.6", lw=0.6, zorder=0)
            pos += 0.5
        ax.set_xticks(ticks, labels)
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(-0.6, pos - 0.9)
        ax.set_ylim(0.0, Y_FILMS_MAX)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax.set_ylabel(r"Anomalous exponent $n$")
        ax.legend(handles=[Line2D([], [], color="black", lw=1.2, ls=S.DASH_THEORY, label=r"Normal diffusion ($n$ = 1)")],
                  loc="lower left")
        C.save_plot(fig, path)
        plt.close(fig)
    out = pd.DataFrame(rows)
    if out["n"].max() > Y_FILMS_MAX or out["n"].min() < 0:
        raise ValueError(f"film n outside 0-{Y_FILMS_MAX}: {out['n'].min():.3f}-{out['n'].max():.3f}")
    return out


def plot_size(path, data: dict, t: pd.DataFrame, fit: dict) -> tuple[np.ndarray, np.ndarray]:
    d = np.linspace(*XLIM_NM, N_CURVE)
    y = model(d / 2, fit["c"])
    w = C.WIDTH_IN["narrow"]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        ax.plot(d, y, color=FIT_COLOR, lw=1.5, zorder=3)
        for r in t.itertuples():
            face, line = S.colors(r.medium, r.size_nominal_nm)
            ax.errorbar([r.diameter_nm], [r.n], yerr=[r.n_err], fmt="s" if r.medium == "buffer" else "o", ms=4, mfc=face,
                        mec=line, mew=0.6, ecolor=line, ls="none", zorder=5, clip_on=False, alpha=POINT_ALPHA, **C.ERR_KW)
        ax.set_xlim(*XLIM_NM)
        ax.set_ylim(*YLIM)
        ax.xaxis.set_major_locator(MultipleLocator(X_MAJOR_NM))
        ax.xaxis.set_minor_locator(MultipleLocator(X_MINOR_NM))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax.set_xlabel(r"Particle diameter $d$ (nm)")
        ax.set_ylabel(r"Anomalous exponent $n$")
        sizes = " and ".join(f"{data['dls']['labels'][s]}" for s in S.HYDROGEL_SIZES)
        ax.legend(handles=[
            Line2D([], [], marker="s", ls="none", mfc="0.8", mec="0.3", ms=4, label=f"Buffer ({sizes} nm)"),
            Line2D([], [], marker="o", ls="none", mfc="0.3", mec="0.3", ms=4, label=r"Hydrogel 20 mg mL$^{-1}$"),
            Line2D([], [], color=FIT_COLOR, lw=1.5,
                   label=rf"$n = 1 - c\,(r/\xi)^2$")
        ], loc="lower left", title=f"", title_fontsize=8)
        C.save_plot(fig, path)
        plt.close(fig)
    return d, y


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("spt")
    out = C.folder("spt_anomal")
    t = size_table(data)
    hyd = t[(t["medium"] == "hydrogel") & (t["fit_key"] == "v1")]
    test = test_fit_c(hyd["r_nm"].to_numpy(), hyd["n_err"].to_numpy())
    print("Synthetic check (real radii and errors):\n" + test.to_string(index=False))

    films = plot_films(out / f"{STEM}_filme", data)
    fits, curves, above = [], {}, {}
    for fit_key, suffix in zip(FITS, ("msd", "msd_locerr")):
        tf = t[t["fit_key"] == fit_key]
        h = tf[tf["medium"] == "hydrogel"]
        res = fit_c(h["r_nm"].to_numpy(), h["n"].to_numpy(), h["n_err"].to_numpy())
        fits.append({"fit": S.METHOD_LABEL[fit_key], "points": "hydrogel 35 and 50 nm", **res})
        d, y = plot_size(out / f"{STEM}_{suffix}", data, tf, res)
        curves["diameter_nm"] = d
        curves[f"n_model_{suffix}"] = y
        above[suffix] = [f"{r.medium} {r.label_dls_nm} nm: n = {r.n:.3f}" for r in tf.itertuples() if r.n > YLIM[1]]
    fit_df = pd.DataFrame(fits)

    C.write_data(t.drop(columns="fit_key"), out / f"{STEM}_daten",
                 "SPT figure 8: anomalous exponent n per size, buffer and hydrogel",
                 notes=("n = weighted mean over the films (weight num_tracks_fit, E002 A), n_err = weighted standard error; "
                        "MSD = 4 D tau^n (V1), MSD + loc. error = 4 D tau^n + 4 sigma^2 (V3), 6 lags.",))
    C.write_data(fit_df, out / f"{STEM}_fit",
                 "SPT figure 8: fit n = 1 - c (r / xi)^2 to the hydrogel n, xi fixed",
                 notes=(f"xi = {XI_NM:g} nm fixed (user 2026-12-10), r = DLS diameter / 2, weighted least squares, absolute "
                        "sigma = n_err, c without bounds; zero crossing d = 2 xi / sqrt(c).",))
    C.write_csv(films, out / f"{STEM}_plotdaten_filme")
    C.write_csv(pd.DataFrame(curves), out / f"{STEM}_plotdaten_modell")
    C.write_csv(test, out / f"{STEM}_test")
    other = data["files"][~data["files"]["size_nominal_nm"].isin(S.HYDROGEL_SIZES)]
    C.write_exclusions([dict(file=r.file, step="sizes shown", parameter="HYDROGEL_SIZES", n_before=1, n_after=0,
                             reason=f"{r.medium} {r.label_dls_nm} nm: only 35 and 50 nm are shown (user, 2026-12-10)")
                        for r in other.itertuples()], out / f"{STEM}_exclusions", "SPT figure 8: films not shown")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "names": S.METHOD_LABEL, "model": "n = 1 - c (r / xi)^2",
                           "xi_nm": XI_NM, "xlim_nm": XLIM_NM, "ylim": YLIM, "y_films_max": Y_FILMS_MAX,
                           "points_above_ylim_drawn_over_edge": above, "fits": fit_df.to_dict("records"),
                           "synthetic_check": test.to_dict("records")})
    print(t.drop(columns=["fit_key", "label_dls_nm"]).round(3).to_string(index=False))
    print(fit_df.round(4).to_string(index=False))
    print("above y = 1:", above)


if __name__ == "__main__":
    main()
