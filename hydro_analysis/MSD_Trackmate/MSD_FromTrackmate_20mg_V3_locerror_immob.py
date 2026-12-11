"""
Compute stage, 20 mg/mL C16 hydrogel, fit variant V3 ("loc_err_immob"):
MSD = 4 D tau^n + 4 sigma^2 over the first 6 lags of every file's eMSD, sigma =
localisation error of the immobilised particles (msd_pipeline.load_sigma_table,
E039 C / E042), no motion-blur term (E047, E068: V3 for the appendix; user request
2026-12-08, series 05 and 06 of MSD_per_file_20mg_045tw.py).

Runs MSD_FromTrackmate_20mg.main() unchanged (all data handling of msd_pipeline.py:
E031, E006 A, E001 A, E003 A, E009 B, 10-frame filter, E002 A) with the settings of
run_spt_v3.py (repository "Test and Other Validations"), but only this compute
script, none of the figure scripts:
  - msd_pipeline.MSD_MODEL = core MSD_MODEL_TAU_MINUS_TE3, 4 D (tau - t_E/3)^n +
    4 sigma^2, and the exposure time passed to perform_msd_analysis_blur_locerror
    set to 0, so the fitted model is 4 D tau^n + 4 sigma^2 (core stores t_E = 0 with
    the fit, core.analysis.msd_fit_curve then draws the same model). The per-file
    table still shows the exposure of the .rec (set by msd_pipeline after the fit).
  - cache and table paths redirected with run_spt_uncorrected_powerlaw.variant_path
    to VARIANT: cache/v3_powerlaw_locerror/msd_20mg_files.pkl and msd_20mg_result.pkl,
    tables in RESULTS/SPT/v3_powerlaw_locerror/msd_20mg_pipeline/ (same locations
    run_spt_v3.py uses). The main caches and the V1 caches are not touched.

Reads the raw TrackMate XML and .rec files read-only and always recomputes.
Before the real data, test_v3_fit_synthetic() fits noise-free model eMSDs and the
eMSD of simulated Brownian trajectories with Gaussian localisation noise and prints
recovered vs. true values (nothing synthetic is saved). After the run, check():
  - per-file D and n against set N6_V3_immob of the settings scan
    (SCAN_PER_FILE, 2026-11-02), relative tolerance CHECK_TOL;
  - eMSD of every file against the V1 cache (cache/uncorrected_powerlaw/
    msd_20mg_files.pkl): the data handling is identical, only the fit differs.
Written to CHECK_CSV.

Output consumed by MSD_per_file_20mg_045tw.py.
"""
from __future__ import annotations

import importlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import trackpy as tp

import hydro_analysis.MSD_Trackmate.run_spt_uncorrected_powerlaw as base
from hydro_analysis.core.analysis import (
    MSD_MODEL_TAU_MINUS_TE3, DEFAULT_MSD_FIT_POINTS, fit_powerlaw_blur_locerror,
)

# ── Configuration ──────────────────────────────────────────────────────────────
VARIANT = "v3_powerlaw_locerror"   # folder name of run_spt_v3.py (user request 2026-11-03)
COMPUTE_MODULE = "hydro_analysis.MSD_Trackmate.MSD_FromTrackmate_20mg"
PIPELINE = "hydro_analysis.MSD_Trackmate.msd_pipeline"
V1_CACHE = base.CACHE_DIR / "uncorrected_powerlaw" / "msd_20mg_files.pkl"
V3_CACHE = base.CACHE_DIR / VARIANT / "msd_20mg_files.pkl"
SCAN_PER_FILE = (base.RESULTS / "Validierungen" / "MSD_Settings_Scan" / "msd_settings_scan_per_file.csv")
SCAN_SET = "N6_V3_immob"
CHECK_TOL = 1e-6                   # relative, numerical agreement only
CHECK_CSV = base.RESULTS / "SPT" / VARIANT / "msd_20mg_pipeline" / "v3_check_20mg.csv"

# synthetic test (test_v3_fit_synthetic only)
SYNTH_SEED = 20261208
SYNTH_FPS = 60.0
SYNTH_D = 0.5            # um^2 s^-n
SYNTH_SIGMA_NM = 118.8
SYNTH_N_TRACKS = 400
SYNTH_N_FRAMES = 60


def test_v3_fit_synthetic() -> None:
    """Recover D and n with fit_powerlaw_blur_locerror(t_E = 0), the V3 fit of this script."""
    dt = 1.0 / SYNTH_FPS
    sigma_um = SYNTH_SIGMA_NM / 1000.0
    lags = dt * np.arange(1, DEFAULT_MSD_FIT_POINTS + 1)
    print("\n── Synthetic test of the V3 fit 4 D tau^n + 4 sigma^2 ──")
    for n_true in (0.5, 0.8, 1.0):
        msd = 4.0 * SYNTH_D * lags ** n_true + 4.0 * sigma_um ** 2
        fit = fit_powerlaw_blur_locerror(pd.Series(msd, index=lags), DEFAULT_MSD_FIT_POINTS, sigma_um, 0.0)
        print(f"  model eMSD, true D = {SYNTH_D}, n = {n_true}: recovered D = {fit['D']:.6f}, n = {fit['n']:.6f}")
    rng = np.random.default_rng(SYNTH_SEED)
    steps = rng.normal(0.0, np.sqrt(2 * SYNTH_D * dt), size=(SYNTH_N_TRACKS, SYNTH_N_FRAMES, 2))
    pos = np.cumsum(steps, axis=1) + rng.normal(0.0, sigma_um, size=(SYNTH_N_TRACKS, SYNTH_N_FRAMES, 2))
    mpp = 0.3
    df = pd.DataFrame({"frame": np.tile(np.arange(SYNTH_N_FRAMES), SYNTH_N_TRACKS),
                       "particle": np.repeat(np.arange(SYNTH_N_TRACKS), SYNTH_N_FRAMES),
                       "x": pos[..., 0].ravel() / mpp + 100.0, "y": pos[..., 1].ravel() / mpp + 100.0})
    emsd = tp.emsd(df, mpp=mpp, fps=SYNTH_FPS)
    fit = fit_powerlaw_blur_locerror(emsd, DEFAULT_MSD_FIT_POINTS, sigma_um, 0.0)
    print(f"  Brownian trajectories ({SYNTH_N_TRACKS} x {SYNTH_N_FRAMES} frames, sigma = {SYNTH_SIGMA_NM} nm, "
          f"no blur, seed {SYNTH_SEED}): true D = {SYNTH_D}, n = 1; recovered D = {fit['D']:.4f} ± "
          f"{fit['D_err']:.4f}, n = {fit['n']:.4f} ± {fit['n_err']:.4f}")


def check() -> pd.DataFrame:
    """Per file: V3 fit vs. settings scan N6_V3_immob, eMSD vs. V1 cache."""
    scan = pd.read_csv(SCAN_PER_FILE)
    scan = scan[scan["set"] == SCAN_SET].set_index("xml_path")
    with open(V3_CACHE, "rb") as f:
        v3 = pickle.load(f)
    with open(V1_CACHE, "rb") as f:
        v1 = {str(k): v for k, v in pickle.load(f).items()}
    rows = []
    for xml, rd in v3.items():
        fit = rd["fit_results_MSD"]
        row = {"file": rd["base_name"], "size_nm": rd["particle_size_nm"], "model": fit["model"],
               "exposure_ms_in_fit": fit["exposure_ms"], "sigma_loc_nm": fit["sigma_loc_nm"],
               "D_v3": fit["D_um2_per_s"], "n_v3": fit["exponent"]}
        if str(xml) in scan.index:
            s = scan.loc[str(xml)]
            row.update({"D_scan": float(s["D"]), "n_scan": float(s["n"]),
                        "scan_rel_diff": max(abs(fit["D_um2_per_s"] / float(s["D"]) - 1),
                                             abs(fit["exponent"] / float(s["n"]) - 1))})
        else:
            row.update({"D_scan": np.nan, "n_scan": np.nan, "scan_rel_diff": np.nan})
        e1 = v1.get(str(xml))
        if e1 is not None:
            a, b = fit["emsd"], e1["fit_results_MSD"]["emsd"]
            row["emsd_identical_to_v1"] = bool(a.index.equals(b.index) and np.allclose(a.values, b.values,
                                                                                       rtol=1e-12, atol=0))
            row["num_tracks_fit_v3"], row["num_tracks_fit_v1"] = rd["num_tracks_fit"], e1["num_tracks_fit"]
        else:
            row["emsd_identical_to_v1"] = False
        rows.append(row)
    out = pd.DataFrame(rows)
    out["scan_ok"] = out["scan_rel_diff"] <= CHECK_TOL
    missing_v1 = sorted(set(v1) - {str(k) for k in v3})
    if missing_v1:
        print(f"Files in the V1 cache but not in V3: {missing_v1}")
    return out


def main() -> None:
    test_v3_fit_synthetic()
    base.VARIANT = VARIANT
    importlib.import_module(COMPUTE_MODULE)
    pipeline = sys.modules[PIPELINE]
    pipeline.MSD_MODEL = MSD_MODEL_TAU_MINUS_TE3
    fit = pipeline.perform_msd_analysis_blur_locerror

    def fit_without_blur(rd, sigma_loc_nm, exposure_ms, *args, **kwargs):
        return fit(rd, sigma_loc_nm, 0.0, *args, **kwargs)

    pipeline.perform_msd_analysis_blur_locerror = fit_without_blur
    changed = [c for c in base.redirect_module_paths() if c[0] in (COMPUTE_MODULE, PIPELINE)]
    print(f"Variante {VARIANT}: Modell {pipeline.MSD_MODEL}, t_E im Fit = 0")
    for mod_name, attr, _old, new in changed:
        print(f"  {mod_name.split('.')[-1]}.{attr}: {new}")
    (base.CACHE_DIR / VARIANT).mkdir(parents=True, exist_ok=True)
    sys.modules[COMPUTE_MODULE].main()

    c = check()
    CHECK_CSV.parent.mkdir(parents=True, exist_ok=True)
    c.to_csv(CHECK_CSV, index=False, encoding="utf-8-sig")
    print(f"\nPrüfung gespeichert: {CHECK_CSV}")
    print(f"  gegen Settings-Scan {SCAN_SET}: {int(c['scan_ok'].sum())}/{len(c)} innerhalb {CHECK_TOL:g} "
          f"(max. rel. Abweichung {c['scan_rel_diff'].max():.2e}; ohne Scan-Eintrag: {int(c['D_scan'].isna().sum())})")
    print(f"  eMSD identisch mit V1-Cache: {int(c['emsd_identical_to_v1'].sum())}/{len(c)}")


if __name__ == "__main__":
    main()
