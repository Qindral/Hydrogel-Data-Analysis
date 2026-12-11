"""
Compute stage, buffer (D0 water measurements), fit variant "MSD + loc. error" (V3, "loc_err_immob"):
MSD = 4 D tau^n + 4 sigma^2 over the first 6 lags of every file's eMSD, sigma = localisation error of the immobilised
particles (msd_pipeline.load_sigma_table, E039 C / E042 B), no motion-blur term (E047, E068). Requested by the user,
2026-12-09 (E072 A: the buffer with and without correction of the localisation error); the buffer counterpart of
MSD_FromTrackmate_20mg_V3_locerror_immob.py, which is used unchanged for its synthetic test.

Runs MSD_FromTrackmate_D0.main() unchanged (all data handling of msd_pipeline.py: E031, E006 A, E001 A, E003 A,
E009 B, 10-frame filter, E002 A), with
  - msd_pipeline.MSD_MODEL = core MSD_MODEL_TAU_MINUS_TE3 and the exposure time passed to
    perform_msd_analysis_blur_locerror set to 0, so the fitted model is 4 D tau^n + 4 sigma^2 (the same patch as the
    hydrogel V3 script);
  - cache and table paths redirected with run_spt_uncorrected_powerlaw.variant_path to VARIANT:
    cache/v3_powerlaw_locerror/msd_d0_results.pkl and msd_d0_result.pkl, tables in
    RESULTS/SPT/v3_powerlaw_locerror/msd_d0_pipeline/. The main caches and the V1 caches are not touched.

Reads the raw TrackMate XML and .rec files read-only and always recomputes. Before the real data the synthetic test
of the hydrogel V3 script runs (noise-free model eMSDs and simulated Brownian tracks, recovered against true values;
nothing synthetic is saved). After the run, check():
  - per-file D and n against set N6_V3_immob of the settings scan (SCAN_PER_FILE), relative tolerance CHECK_TOL;
  - eMSD of every file against the V1 buffer cache (cache/uncorrected_powerlaw/msd_d0_results.pkl): the data handling
    is identical, only the fit differs.
Written to CHECK_CSV.

Output consumed by hydro_analysis/grafiken_data/daten_pickeln.py (spt) for abb_spt6_lokalisierungsfehler.py.
"""
from __future__ import annotations

import importlib
import pickle
import sys

import numpy as np
import pandas as pd

import hydro_analysis.MSD_Trackmate.run_spt_uncorrected_powerlaw as base
from hydro_analysis.core.analysis import MSD_MODEL_TAU_MINUS_TE3
from hydro_analysis.MSD_Trackmate.MSD_FromTrackmate_20mg_V3_locerror_immob import (
    CHECK_TOL, SCAN_PER_FILE, SCAN_SET, test_v3_fit_synthetic,
)

# ── Configuration ──────────────────────────────────────────────────────────────
VARIANT = "v3_powerlaw_locerror"   # same folder as the hydrogel V3 run
COMPUTE_MODULE = "hydro_analysis.MSD_Trackmate.MSD_FromTrackmate_D0"
PIPELINE = "hydro_analysis.MSD_Trackmate.msd_pipeline"
V1_CACHE = base.CACHE_DIR / "uncorrected_powerlaw" / "msd_d0_results.pkl"
V3_CACHE = base.CACHE_DIR / VARIANT / "msd_d0_results.pkl"
CHECK_CSV = base.RESULTS / "SPT" / VARIANT / "msd_d0_pipeline" / "v3_check_d0.csv"


def check() -> pd.DataFrame:
    """Per file: V3 fit vs. settings scan N6_V3_immob, eMSD vs. the V1 buffer cache."""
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
        print(f"Files in the V1 buffer cache but not in V3: {missing_v1}")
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
    print(f"Variant {VARIANT} (buffer): model {pipeline.MSD_MODEL}, t_E in the fit = 0")
    for mod_name, attr, _old, new in changed:
        print(f"  {mod_name.split('.')[-1]}.{attr}: {new}")
    if not any(str(new).endswith(str(V3_CACHE.name)) and VARIANT in str(new) for _m, _a, _o, new in changed):
        raise RuntimeError("The buffer cache path was not redirected to the V3 folder; nothing is run.")
    (base.CACHE_DIR / VARIANT).mkdir(parents=True, exist_ok=True)
    sys.modules[COMPUTE_MODULE].main()

    c = check()
    CHECK_CSV.parent.mkdir(parents=True, exist_ok=True)
    c.to_csv(CHECK_CSV, index=False, encoding="utf-8-sig")
    print(f"\nCheck written: {CHECK_CSV}")
    print(f"  against settings scan {SCAN_SET}: {int(c['scan_ok'].sum())}/{len(c)} within {CHECK_TOL:g} "
          f"(max. rel. difference {c['scan_rel_diff'].max():.2e}; without scan entry: {int(c['D_scan'].isna().sum())})")
    print(f"  eMSD identical to the V1 buffer cache: {int(c['emsd_identical_to_v1'].sum())}/{len(c)}")


if __name__ == "__main__":
    main()
