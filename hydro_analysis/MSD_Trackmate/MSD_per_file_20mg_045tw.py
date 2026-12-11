"""
Per-file MSD figure series at 0.45 text width — 20 mg/mL C16 hydrogel (user,
2026-12-08). Every analysed movie of MSD_per_file_20mg.py, as single figures
(width 0.45 x 6.30 in, height = width / 1.42, PDF, Styleguide v2 otherwise).
Fit models after E068 (user, 2026-12-08): no fit with motion blur; plain power law
4 D tau^n over 6 lags (V1); for the appendix 4 D tau^n + 4 sigma^2 (V3, sigma of the
immobilised particles).

Six series, one subfolder each below OUT_ROOT (FIGURES; user, 2026-12-08):
  V1, cache/uncorrected_powerlaw/msd_20mg_files.pkl (run_spt_uncorrected_powerlaw.py)
  01_imsd_powerlaw                    iMSD of every track in the eMSD, nothing else
                                      (no eMSD, no fit, no Stokes-Einstein)
  02_emsd_powerlaw                    eMSD, Stokes-Einstein 4 D0 tau, V1 fit, inset
                                      MSD / 4 D0 tau over the fitted lags (as Abb24)
  03_emsd_pooled_powerlaw             per particle size all eMSDs in one plot, each
                                      with its V1 fit, plus Stokes-Einstein
  04_trajectories                     all tracks that enter the eMSD (no subsampling),
                                      camera field of view (TIFF header), scale bar
  V3, cache/v3_powerlaw_locerror/msd_20mg_files.pkl
      (MSD_FromTrackmate_20mg_V3_locerror_immob.py)
  05_emsd_powerlaw_locerror           as 02 with the V3 fit
  06_emsd_pooled_powerlaw_locerror    as 03 with the V3 fit
File names: <stem>.pdf per movie (stem = MSD_perfile_D0.movie_stem), and
hydrogel_<DLS>nm_emsd_pooled.pdf for the pooled figures.

"Pooled" means the per-file eMSDs of one size drawn together; no trajectories of
different files are combined and nothing is refitted here (consumer stage). Plotted
are the first MSD_MAX_POINTS lags, as in MSD_per_file_20mg.py; the fits use the lags
stored with the fit (6). D0 is Stokes-Einstein at the DLS size (as in Abb24). In
OUT_ROOT: hydrogel_045tw_index_<v1|v3>.csv (file, size, tracks, D, n) and
hydrogel_045tw_exclusions.csv (files without eMSD).

Upstream data handling (msd_pipeline.py): one analysis per movie (E031), fps rule
(E003 A), edge-artifact removal (E001 A, detections within 3 % of the border
dropped, tracks split), drift subtraction at >= 30 tracks per frame (E009 B),
10-frame filter.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

from hydro_analysis.core.io import get_dls_reference_maps, get_dls_sizes, get_dls_labels
from hydro_analysis.core.analysis import DEFAULT_MSD_FIT_POINTS, msd_fit_curve
from hydro_analysis.core.physics import calculate_theoretical_diffusion
from hydro_analysis.MSD_Trackmate.MSD_per_file_publication import clip_msd_points, _add_log_minor_ticks, _nice_length
from hydro_analysis.MSD_Trackmate.MSD_perfile_D0 import movie_stem, RESULTS
from hydro_analysis.MSD_Trackmate.Validation_Claude.Correlations import SIZE_COLORS

# ── Configuration ──────────────────────────────────────────────────────────────
CACHE_DIR = Path(__file__).parent / "cache"
FITS = {   # E068, decided by user, 2026-12-08
    "v1": {"cache": CACHE_DIR / "uncorrected_powerlaw" / "msd_20mg_files.pkl",
           "fit_label": r"Power-law fit $4D\tau^n$", "model_id": "powerlaw"},
    "v3": {"cache": CACHE_DIR / "v3_powerlaw_locerror" / "msd_20mg_files.pkl",
           "fit_label": r"Fit $4D\tau^n + 4\sigma^2$", "model_id": "tau_minus_tE_over_3"},
}
OUT_ROOT = RESULTS / "SPT" / "eMSD_all_movies_045tw"
FIGURES = [   # (subfolder, fit, kind); requested by user, 2026-12-08
    ("01_imsd_powerlaw", "v1", "imsd"),
    ("02_emsd_powerlaw", "v1", "emsd"),
    ("03_emsd_pooled_powerlaw", "v1", "pooled"),
    ("04_trajectories", "v1", "trajectories"),
    ("05_emsd_powerlaw_locerror", "v3", "emsd"),
    ("06_emsd_pooled_powerlaw_locerror", "v3", "pooled"),
]
MEDIUM = "hydrogel"
MSD_MAX_POINTS = 22               # plotted lags, as MSD_per_file_20mg.py
YLIM = (0.01, 100.0)              # MSD (um^2), as MSD_perfile_D0.YLIM
STYLE = Path(__file__).resolve().parents[1] / "thesis.mplstyle"
FIG_W = 0.45 * 6.30               # 0.45 text width; requested by user, 2026-12-08
FIG_H = FIG_W / 1.42
MARGINS = {"left": 0.50, "right": 0.07, "bottom": 0.36, "top": 0.07}   # inches
COLOR_THEORY, DASH_THEORY = "black", (0, (4, 3))
COLOR_FIT, FIT_LW = "#de1f1f", 0.8          # as MSD_perfile_D0 (user, 2026-10-27)
COLOR_IMSD, IMSD_ALPHA, IMSD_LW = "black", 0.3, 0.4
EMSD_MS = 3.5
POOLED_MS, POOLED_ALPHA, POOLED_FIT_LW = 2.5, 0.6, 0.6
TRAJ_LW, TRAJ_ALPHA = 0.4, 0.6


def _data_axes(fig: plt.Figure) -> plt.Axes:
    m = MARGINS
    return fig.add_axes((m["left"] / FIG_W, m["bottom"] / FIG_H, (FIG_W - m["left"] - m["right"]) / FIG_W,
                         (FIG_H - m["bottom"] - m["top"]) / FIG_H))


def _format_msd_axes(ax: plt.Axes, xmin: float, xmax: float) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xmin / 1.25, xmax * 1.25)
    ax.set_ylim(*YLIM)
    _add_log_minor_ticks(ax)
    ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    ax.set_xlabel(r"Lag time $\tau$ (s)")
    ax.set_ylabel(r"MSD (µm$^2$)")


def _legend(ax: plt.Axes, handles: list) -> None:
    ax.legend(handles=handles, loc="upper left", handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)


def _theory_handle() -> Line2D:
    return Line2D([0], [0], color=COLOR_THEORY, linewidth=1.2, linestyle=DASH_THEORY,
                  label=r"Stokes–Einstein $4D_0\tau$")


def _emsd_arrays(fit: dict) -> tuple[np.ndarray, np.ndarray]:
    emsd = fit["emsd"]
    lag, ev = emsd.index.values.astype(float), emsd.values.astype(float)
    valid = ev > 0
    return lag[valid], ev[valid]


def _save(fig: plt.Figure, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file)
    plt.close(fig)


def plot_imsd(rd: dict, out_file: Path) -> None:
    """iMSD of every track in the eMSD; no eMSD, no fit, no Stokes-Einstein."""
    imsd = rd["fit_results_MSD"]["imsd"]
    lag = imsd.index.values.astype(float)
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(FIG_W, FIG_H), layout="none")
        ax = _data_axes(fig)
        ax.plot(lag, imsd.where(imsd > 0).values.astype(float), color=COLOR_IMSD, alpha=IMSD_ALPHA,
                linewidth=IMSD_LW, rasterized=True)
        _format_msd_axes(ax, lag.min(), lag.max())
        _legend(ax, [Line2D([0], [0], color=COLOR_IMSD, alpha=IMSD_ALPHA, linewidth=IMSD_LW,
                            label=f"iMSD, {imsd.shape[1]} tracks")])
        _save(fig, out_file)


def plot_emsd(rd: dict, D_theo: float, label_nm: int, fit_label: str, out_file: Path) -> None:
    """eMSD, Stokes-Einstein and fit, with the MSD / 4 D0 tau inset."""
    fit = rd["fit_results_MSD"]
    _base, dark = SIZE_COLORS[float(rd["particle_size_nm"])]
    lag, ev = _emsd_arrays(fit)
    t = np.logspace(np.log10(lag.min()), np.log10(lag.max()), 300)
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(FIG_W, FIG_H), layout="none")
        ax = _data_axes(fig)
        ax.plot(t, 4.0 * D_theo * t, color=COLOR_THEORY, linewidth=1.2, linestyle=DASH_THEORY, zorder=3)
        ax.plot(t, msd_fit_curve(fit, t), color=COLOR_FIT, linewidth=FIT_LW, zorder=4)
        ax.plot(lag, ev, linestyle="none", marker="o", markersize=EMSD_MS, markerfacecolor=dark,
                markeredgecolor=dark, markeredgewidth=0.6, zorder=5)
        _format_msd_axes(ax, lag.min(), lag.max())
        _legend(ax, [Line2D([0], [0], linestyle="none", marker="o", markersize=EMSD_MS, markerfacecolor=dark,
                            markeredgecolor=dark, markeredgewidth=0.6, label=f"eMSD ({label_nm} nm)"),
                     _theory_handle(), Line2D([0], [0], color=COLOR_FIT, linewidth=FIT_LW, label=fit_label)])
        _normalised_inset(ax, fit, D_theo, dark)
        _save(fig, out_file)


def _normalised_inset(ax: plt.Axes, fit: dict, D_theo: float, dark: str) -> None:
    """MSD / 4 D0 tau of the eMSD and of the fit over the fitted lags (inset of Abb24)."""
    n_fit = int(fit.get("fit_points", DEFAULT_MSD_FIT_POINTS))
    emsd = fit["emsd"]
    lag_all, ev_all = emsd.index.values.astype(float), emsd.values.astype(float)
    mask = (ev_all > 0) & (np.arange(len(lag_all)) < n_fit)
    lag_fit, ev_fit = lag_all[mask], ev_all[mask]
    axin = ax.inset_axes([0.60, 0.13, 0.37, 0.33])
    axin.axhline(1.0, color=COLOR_THEORY, linewidth=1.0, linestyle=DASH_THEORY, zorder=3)
    norm_y = [1.0]
    if lag_fit.size >= 2:
        t = np.logspace(np.log10(lag_fit[0]), np.log10(lag_fit[-1]), 150)
        y_fit = msd_fit_curve(fit, t) / (4.0 * D_theo * t)
        y_emsd = ev_fit / (4.0 * D_theo * lag_fit)
        axin.plot(t, y_fit, color=COLOR_FIT, linewidth=FIT_LW, zorder=4)
        axin.plot(lag_fit, y_emsd, linestyle="none", marker="o", markersize=2.5, markerfacecolor=dark,
                  markeredgecolor=dark, markeredgewidth=0.4, zorder=5)
        norm_y += y_fit.tolist() + y_emsd.tolist()
        axin.set_xlim(lag_fit[0] * 0.85, lag_fit[-1] * 1.15)
    axin.set_xscale("log")
    axin.set_yscale("log")
    fin = [v for v in norm_y if np.isfinite(v) and v > 0]
    axin.set_ylim(min(fin) * 0.6, max(fin) * 1.6)
    _add_log_minor_ticks(axin)
    axin.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axin.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    axin.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    axin.tick_params(which="both", labelsize=6, pad=1.0)
    axin.set_xlabel(r"$\tau$ (s)", fontsize=6, labelpad=0.5)
    axin.set_ylabel(r"MSD$/4D_0\tau$", fontsize=6, labelpad=0.5)


def plot_trajectories(rd: dict, out_file: Path) -> int:
    """All tracks that enter the eMSD (iMSD columns), camera field of view, scale bar.
    Returns the number of tracks drawn."""
    mpp = float(rd["mpp"])
    if not rd.get("tif_path"):
        raise ValueError(f"{rd['base_name']}: no tif_path, camera field of view unknown")
    with tifffile.TiffFile(rd["tif_path"]) as tif:
        height_px, width_px = tif.pages[0].shape[:2]
    width_um, height_um = width_px * mpp, height_px * mpp
    tracks = rd["tracks_df"]
    traj = tracks[tracks["particle"].isin(set(rd["fit_results_MSD"]["imsd"].columns))]
    pad = 0.04
    scale = min((FIG_W - 2 * pad) / width_um, (FIG_H - 2 * pad) / height_um)
    w_in, h_in = width_um * scale, height_um * scale
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(FIG_W, FIG_H), layout="none")
        ax = fig.add_axes(((FIG_W - w_in) / 2 / FIG_W, (FIG_H - h_in) / 2 / FIG_H, w_in / FIG_W, h_in / FIG_H))
        for _pid, g in traj.sort_values("frame").groupby("particle"):
            ax.plot(g["x"].to_numpy(float) * mpp, g["y"].to_numpy(float) * mpp, color="black",
                    linewidth=TRAJ_LW, alpha=TRAJ_ALPHA, rasterized=True)
        ax.set_xlim(0, width_um)
        ax.set_ylim(height_um, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(which="both", top=False, right=False, left=False, bottom=False)
        bar = _nice_length(width_um / 5.0)
        x_r, y_b = width_um * 0.95, height_um * 0.93
        ax.plot([x_r - bar, x_r], [y_b, y_b], color="black", linewidth=2.0, solid_capstyle="butt")
        ax.text(x_r - bar / 2, y_b - height_um * 0.03, f"{bar:g} µm", ha="center", va="bottom", fontsize=8)
        _save(fig, out_file)
    return int(traj["particle"].nunique())


def plot_pooled(rds: list[dict], D_theo: float, label_nm: int, fit_label: str, out_file: Path) -> None:
    """All eMSDs of one particle size, each with its own fit, plus Stokes-Einstein."""
    base, dark = SIZE_COLORS[float(rds[0]["particle_size_nm"])]
    lags = np.concatenate([_emsd_arrays(r["fit_results_MSD"])[0] for r in rds])
    t_all = np.logspace(np.log10(lags.min()), np.log10(lags.max()), 300)
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(FIG_W, FIG_H), layout="none")
        ax = _data_axes(fig)
        for rd in rds:
            fit = rd["fit_results_MSD"]
            lag, ev = _emsd_arrays(fit)
            t = np.logspace(np.log10(lag.min()), np.log10(lag.max()), 200)
            ax.plot(t, msd_fit_curve(fit, t), color=COLOR_FIT, linewidth=POOLED_FIT_LW, alpha=POOLED_ALPHA, zorder=4)
            ax.plot(lag, ev, linestyle="none", marker="o", markersize=POOLED_MS, markerfacecolor=base,
                    markeredgecolor=dark, markeredgewidth=0.4, alpha=POOLED_ALPHA, zorder=5)
        ax.plot(t_all, 4.0 * D_theo * t_all, color=COLOR_THEORY, linewidth=1.2, linestyle=DASH_THEORY, zorder=6)
        _format_msd_axes(ax, lags.min(), lags.max())
        _legend(ax, [Line2D([0], [0], linestyle="none", marker="o", markersize=POOLED_MS, markerfacecolor=base,
                            markeredgecolor=dark, markeredgewidth=0.4, alpha=POOLED_ALPHA,
                            label=f"eMSD ({label_nm} nm), {len(rds)} files"),
                     _theory_handle(),
                     Line2D([0], [0], color=COLOR_FIT, linewidth=POOLED_FIT_LW, alpha=POOLED_ALPHA,
                            label=fit_label)])
        _save(fig, out_file)


def load_fit(key: str, exclusions: list) -> list[tuple[dict, int, float, str]]:
    """[(clipped result_dict, DLS label, D0, stem)] of one cache, sorted by size and name."""
    cfg = FITS[key]
    if not cfg["cache"].exists():
        raise FileNotFoundError(f"Kein Cache gefunden: {cfg['cache']}; bitte zuerst das zugehörige "
                                "Compute-Skript ausführen (siehe Docstring).")
    with open(cfg["cache"], "rb") as f:
        results = pickle.load(f)
    print(f"Cache {key}: {cfg['cache']} ({len(results)} Dateien)")
    dls_sizes, dls_labels = get_dls_sizes(), get_dls_labels()
    size_override = get_dls_reference_maps()["size_override_nm"]
    out = []
    for rd in sorted(results.values(), key=lambda r: (r["particle_size_nm"], r["base_name"])):
        fit = rd.get("fit_results_MSD")
        if fit is None or fit.get("emsd") is None or fit["emsd"].empty:
            exclusions.append({"file": rd["base_name"], "step": f"no_emsd_{key}", "parameter": "", "n_before": 1,
                               "n_after": 0, "reason": "no eMSD in the cache, no figure"})
            continue
        if fit.get("model_id") != cfg["model_id"]:
            raise ValueError(f"{rd['base_name']}: model {fit.get('model_id')!r} in {cfg['cache']}, "
                             f"expected {cfg['model_id']!r}")
        size_nm = rd["particle_size_nm"]
        label_nm = dls_labels.get(size_nm, int(size_nm))
        D_theo = calculate_theoretical_diffusion(
            particle_size_nm=dls_sizes.get(size_nm, size_override.get(size_nm, size_nm)))
        out.append((clip_msd_points(rd, MSD_MAX_POINTS), label_nm, D_theo, movie_stem(rd, MEDIUM, label_nm)))
    return out


def index_table(entries: list, key: str) -> pd.DataFrame:
    rows = []
    for rd, label_nm, D_theo, stem in entries:
        fit = rd["fit_results_MSD"]
        rows.append({"file": rd["base_name"], "figure_stem": stem, "size_nominal_nm": rd["particle_size_nm"],
                     "label_dls_nm": label_nm, "num_tracks": rd["num_tracks"],
                     "num_tracks_fit": rd["num_tracks_fit"], "lags_plotted": len(fit["emsd"]),
                     "fit": key, "model": fit.get("model"), "fit_points": fit.get("fit_points"),
                     "exposure_ms_in_fit": fit.get("exposure_ms"), "sigma_loc_nm": fit.get("sigma_loc_nm"),
                     "D_um2_per_s": fit["D_um2_per_s"], "D_error": fit["D_error"],
                     "exponent": fit["exponent"], "exponent_error": fit["exponent_error"],
                     "D0_stokes_einstein_um2_per_s": D_theo})
    return pd.DataFrame(rows)


def main() -> None:
    exclusions: list[dict] = []
    data = {key: load_fit(key, exclusions) for key in FITS}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for sub, key, kind in FIGURES:
        folder = OUT_ROOT / sub
        entries, fit_label = data[key], FITS[key]["fit_label"]
        if kind == "pooled":
            by_size: dict = {}
            for rd, label_nm, D_theo, _stem in entries:
                by_size.setdefault(label_nm, (D_theo, []))[1].append(rd)
            for label_nm, (D_theo, rds) in sorted(by_size.items()):
                plot_pooled(rds, D_theo, label_nm, fit_label, folder / f"{MEDIUM}_{label_nm}nm_emsd_pooled.pdf")
            print(f"  {sub}: {len(by_size)} Abbildungen ({', '.join(f'{k} nm: {len(v[1])} Dateien' for k, v in sorted(by_size.items()))})")
            continue
        n_tracks = 0
        for rd, label_nm, D_theo, stem in entries:
            if kind == "imsd":
                plot_imsd(rd, folder / f"{stem}.pdf")
            elif kind == "emsd":
                plot_emsd(rd, D_theo, label_nm, fit_label, folder / f"{stem}.pdf")
            elif kind == "trajectories":
                n_tracks += plot_trajectories(rd, folder / f"{stem}.pdf")
            else:
                raise ValueError(f"unknown figure kind {kind!r}")
        extra = f", {n_tracks} Spuren gezeichnet" if kind == "trajectories" else ""
        print(f"  {sub}: {len(entries)} Abbildungen{extra}")
    for key, entries in data.items():
        index_table(entries, key).to_csv(OUT_ROOT / f"{MEDIUM}_045tw_index_{key}.csv", index=False,
                                         encoding="utf-8-sig")
    pd.DataFrame(exclusions, columns=["file", "step", "parameter", "n_before", "n_after", "reason"]).to_csv(
        OUT_ROOT / f"{MEDIUM}_045tw_exclusions.csv", index=False, encoding="utf-8-sig")
    print(f"Ausgabe: {OUT_ROOT} ({len(exclusions)} Dateien ohne Abbildung)")


if __name__ == "__main__":
    main()
