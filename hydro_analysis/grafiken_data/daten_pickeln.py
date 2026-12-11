"""
Grafiken_Data, data stage: collects the data of the FRAP, rheology and FluidFM figures into one pickle per topic
(user, 2026-12-07: "lass die Daten zusammen pickeln"; FRAP: "alle Daten der recovery curves und der Werte des fits in
einer pkl Datei"). Nothing is fitted or recomputed here; every value is copied from the existing caches of the
analysis pipelines. Data that no cache holds (FRAP image series, FluidFM force curves, zeta records, SPT film frames)
come from the raw-import pickles in 00_Daten_pkl/roh written by rohdaten_einlesen.py (user, 2026-12-09: only that
script reads raw files; this one reads only pkl and csv files). Run rohdaten_einlesen.py first.

FRAP  -> 00_Daten_pkl/frap_daten.pkl
  Sources: hydro_analysis/FRAP/cache/frap_v2_phase1.pkl (frap_analysis_v2.py) and
  hydro_analysis/FRAP/cache/frap_kang_result.pkl (frap_kang_analysis.py); run those first. The pre-bleach ROI
  intensities of the Kang curves come from hydro_analysis/FRAP/cache/frap_pyfrap_inputs.pkl (frap_pyfrap_inputs.py),
  the input cache of frap_kang_analysis.py.
  "measurements": the v2 result table (one row per measurement, all fit values and QC gates) joined with the Kang
      result table, whose columns carry the prefix "kang2012_" (the v2 table has an older column D_kang_um2_s of its
      own; the Kang et al. 2012 analysis decided in E061/E062 is kang2012_D_kang_um2_s).
  "curves": per measurement t_s, pre_t_s, the double-normalised recovery F_norm with F_roi, F_ref and their pre-bleach
      values, the exponential recovery fit (parameters, residuals) and the fit evaluated at t_s
      (frap_analysis_v2._recovery_model with the cached parameters), the radial profiles I_post/I_pre of every post-bleach
      frame with their Gaussian fit values, the propagation fit profiles, and the Kang F(t) and first post-bleach profile.
      Kang pre-bleach values (user, 2026-12-08, for the recovery figure): "pre_t_s" and "F_pre" in "kang2012",
      F_pre = frap_kang_analysis.kang_curve of every pre-bleach ROI intensity, i.e. the normalised pre-bleach frames
      whose mean is F_inf = F_i = 1 (kang_f_inf, E061); all pre-bleach frames are stored.
  "controls", "control_curves", "control_exclusions" (nofitc_2, nofitc_3, user 2026-10-27), "summary_v2",
      "summary_kang", "ratios_v2", "loo_v2", "synthetic_v2", "config_v2".
  "image_series": all raw frames of the measurement shown in abb_frap1_bildserie.py, from
      00_Daten_pkl/roh/frap_bildserie_roh.pkl (rohdaten_einlesen.frap_image_series, frap_analysis_v2.load_measurement):
      "pre" and "post" stacks (frames, rows, cols) with their time axes "pre_t_s" and "post_t_s", unprocessed 8-bit
      green channel.
  Also written: frap_messwerte.csv (the measurement table) and frap_recovery_kurven.csv (all curves, long
  format) in 00_Daten_pkl.
Rheology -> 00_Daten_pkl/rheologie_daten.pkl
  Source: hydro_analysis/Rheology/cache/rheo_hyd20_results.pkl (Rheo_Hyd20_Compute.py). The run selection
  "qc_filtered" (E008, E025) and the pooled mesh size of the specimens younger than 10 d (17.5 nm in Data.tex) are taken
  with the functions of rheo_hyd20_key_figures.py (imported, not copied).
FluidFM -> 00_Daten_pkl/fluidfm_daten.pkl
  Raw force curves (approach "Ex", retract "Re") of the three coatings on hydrogel and glass, from
  00_Daten_pkl/roh/fluidfm_roh.pkl (rohdaten_einlesen.fluidfm, afm_force_distance_curve.load_segments; nm and nN, no
  baseline correction, no binning). The files not read there (byte-identical copies) are logged.
Zeta potential, 5 µm particles -> 00_Daten_pkl/zeta_5um_daten.pkl (user, 2026-12-08: "speichere das Zetapotenzial mit
  den 5 Mikrometer-Partikeln ab", with the remark that the user suspects this measurement to be faulty)
  Every measurement of the Kalliope projects (.apkw), from 00_Daten_pkl/roh/zeta_5um_roh.pkl
  (rohdaten_einlesen.zeta_5um, litesizer_measurement_inventory.read_apkw), unchanged (no averaging, no exclusion);
  coating (BSA, PEG, uncoated) from the measurement name. The .xlsx exports and .xps reports of the same folder are
  logged as not read; the three size measurements are kept in the pickle (mode "size") and logged as not used for zeta.
SPT D_eff/D0 for the Amsden figure -> 00_Daten_pkl/spt_amsden_daten.pkl
  Source: MSD_Trackmate/cache/uncorrected_powerlaw/msd_20mg_result.pkl (V1 power law 4 D tau^n, the SPT result shown
  since E047; run_spt_uncorrected_powerlaw.py). D_eff/D0 per size and its error exactly as in
  MSD_Deff_over_D0_vs_Size_20mg_Amsden.main (DLS D0 from core.io.get_dls_reference_maps, Gaussian ratio error with
  _ratio_with_error of the WeightedAvg script, x = DLS z-average diameter).
SPT, all SPT figures -> 00_Daten_pkl/spt_daten.pkl (user, 2026-12-09: SPT figures; read only csv or pkl files)
  Sources, all caches or tables of the pipeline (run_spt_uncorrected_powerlaw.py,
  MSD_FromTrackmate_20mg_V3_locerror_immob.py and MSD_FromTrackmate_D0_V3_locerror_immob.py), no raw file:
    MSD_Trackmate/cache/uncorrected_powerlaw/msd_d0_results.pkl and msd_20mg_files.pkl: per-file result dicts, V1 power
      law 4 D tau^n over 6 lags (E047, E068), buffer (all sizes) and hydrogel 20 mg/mL (35 and 50 nm);
    MSD_Trackmate/cache/uncorrected_powerlaw/msd_d0_result.pkl and msd_20mg_result.pkl: per-size weighted averages
      (weight num_tracks_fit, E002 A);
    MSD_Trackmate/cache/v3_powerlaw_locerror/msd_20mg_files.pkl, msd_20mg_result.pkl, msd_d0_results.pkl and
      msd_d0_result.pkl: hydrogel and buffer V3 ("MSD + loc. error"), 4 D tau^n + 4 sigma^2 with sigma of the
      immobilised particles (appendix, E068; buffer E072 A);
    MSD_Trackmate/cache/uncorrected_powerlaw/track_length_bias_d0.pkl and track_length_bias_20mg.pkl: per-track fits
      with the V1 model over 6 lags (registry row "Per-track MSD fits");
    the exclusion tables of the pipeline in RESULTS/SPT/uncorrected_powerlaw and RESULTS/SPT/v3_powerlaw_locerror (csv);
    core.io.get_dls_reference_maps (Litesizer/cache/dls_reference.pkl): DLS diameter and D0 per size;
    00_Daten_pkl/roh/spt_bilder_roh.pkl (rohdaten_einlesen.spt_frames): frames of the trajectory films (E074).
  "files": one row per analysed film (medium, size, V1 D and n with errors, num_tracks, num_tracks_fit, mpp, fps,
      exposure, chamber, day, repeat and loading group A/B of the hydrogel films (first letter of the chamber token,
      user 2026-12-09: A = surface loading / on top, B = injection), V3 D, n and sigma of every film, tif path);
  "curves": per film the cached iMSD (DataFrame, one column per track) and eMSD (Series), lag time in s;
  "tracks": per film the cached tracks_df (frame, particle, x, y in px; after the edge filter, E001 A);
  "track_fits": the per-track fits of both media; "size_results": the per-size averages (V1 buffer, V1 and V3
      hydrogel); "dls": the DLS maps; "upstream_exclusions": the pipeline exclusion tables, unchanged;
      "frames": the film frames of spt_bilder_roh.pkl.
Naming in the figures (user, 2026-12-09): V1 = "MSD", V3 = "MSD + loc. error".
Each part writes an exclusion log next to its pickle.
Consumers: abb_frap1_bildserie.py, abb_frap2_deff_d0.py, abb_frap3_recovery_kurven.py, abb_rheo1_moduln_gelalter.py, abb_fluidfm1_kraftkurven.py,
abb_zeta1_5um_partikel.py, abb_amsden_spt_frap.py, abb_spt1_trajektorien.py, abb_spt2_imsd_je_film.py,
abb_spt3_d_je_film.py, abb_spt4_histogramme_d_n.py, abb_spt5_emsd_wasser_hydrogel.py,
abb_spt6_lokalisierungsfehler.py, abb_spt7_deff_d0_groesse.py, abb_spt8_anomaler_exponent.py.
"""
from __future__ import annotations

import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from hydro_analysis.grafiken_data import _common as C

# ── Configuration ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[1]
FRAP_V2_CACHE = REPO / "FRAP" / "cache" / "frap_v2_phase1.pkl"
FRAP_KANG_CACHE = REPO / "FRAP" / "cache" / "frap_kang_result.pkl"
FRAP_KANG_INPUTS = REPO / "FRAP" / "cache" / "frap_pyfrap_inputs.pkl"
RHEO_CACHE = REPO / "Rheology" / "cache" / "rheo_hyd20_results.pkl"
SPT_V1_CACHE = REPO / "MSD_Trackmate" / "cache" / "uncorrected_powerlaw" / "msd_20mg_result.pkl"   # E047: V1 shown
SPT_CACHE = REPO / "MSD_Trackmate" / "cache"
SPT_SOURCES = {   # E047 / E068: V1 main result ("MSD"), V3 appendix ("MSD + loc. error"); buffer V3: E072 A
    ("buffer", "v1"): SPT_CACHE / "uncorrected_powerlaw" / "msd_d0_results.pkl",
    ("hydrogel", "v1"): SPT_CACHE / "uncorrected_powerlaw" / "msd_20mg_files.pkl",
    ("buffer", "v3"): SPT_CACHE / "v3_powerlaw_locerror" / "msd_d0_results.pkl",
    ("hydrogel", "v3"): SPT_CACHE / "v3_powerlaw_locerror" / "msd_20mg_files.pkl",
}
SPT_SIZE_RESULTS = {
    ("buffer", "v1"): SPT_CACHE / "uncorrected_powerlaw" / "msd_d0_result.pkl",
    ("hydrogel", "v1"): SPT_CACHE / "uncorrected_powerlaw" / "msd_20mg_result.pkl",
    ("buffer", "v3"): SPT_CACHE / "v3_powerlaw_locerror" / "msd_d0_result.pkl",
    ("hydrogel", "v3"): SPT_CACHE / "v3_powerlaw_locerror" / "msd_20mg_result.pkl",
}
SPT_TRACK_FITS = {"buffer": SPT_CACHE / "uncorrected_powerlaw" / "track_length_bias_d0.pkl",
                  "hydrogel": SPT_CACHE / "uncorrected_powerlaw" / "track_length_bias_20mg.pkl"}
SPT_RESULTS = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data\SPT")
SPT_UPSTREAM_EXCLUSIONS = {
    "buffer v1 pipeline": SPT_RESULTS / "uncorrected_powerlaw" / "msd_d0_pipeline" / "msd_d0_exclusions.csv",
    "hydrogel v1 pipeline": SPT_RESULTS / "uncorrected_powerlaw" / "msd_20mg_pipeline" / "msd_20mg_exclusions.csv",
    "buffer v3 pipeline": SPT_RESULTS / "v3_powerlaw_locerror" / "msd_d0_pipeline" / "msd_d0_exclusions.csv",
    "hydrogel v3 pipeline": SPT_RESULTS / "v3_powerlaw_locerror" / "msd_20mg_pipeline" / "msd_20mg_exclusions.csv",
    "per-track fits v1": SPT_RESULTS / "uncorrected_powerlaw" / "track_length_bias" / "track_length_bias_exclusions.csv",
}
IMAGE_SERIES_ID = "gel_B1_1"   # decided by user, 2026-10-22 (E029 A): QC-passed gel measurement with the largest K0
ZETA_COATING_PATTERNS = {"BSA": r"^BSA", "PEG": r"^PEG", "Uncoated": r"^n\.?c\.?\s"}   # from the measurement names


def _read(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the compute script named in its docstring first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _dump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  pickle {path}")


# ── FRAP ───────────────────────────────────────────────────────────────────────

def frap() -> None:
    from hydro_analysis.FRAP.frap_analysis_v2 import _recovery_model
    from hydro_analysis.FRAP.frap_kang_analysis import kang_curve

    v2, kang, kang_in = _read(FRAP_V2_CACHE), _read(FRAP_KANG_CACHE), _read(FRAP_KANG_INPUTS)
    res = v2["results"].copy()
    kres = kang["results"].add_prefix("kang2012_").rename(columns={"kang2012_measurement_id": "measurement_id"})
    measurements = res.merge(kres, on="measurement_id", how="left", validate="one_to_one")
    exclusions = [dict(file=r.file, step="Kang et al. 2012 analysis", parameter="frap_pyfrap_inputs.pkl",
                       n_before=1, n_after=0, reason=f"{r.measurement_id}: not in frap_kang_result.pkl "
                                                     "(left out upstream, E017: saturated pixels)")
                  for r in res.itertuples() if r.measurement_id not in set(kang["results"]["measurement_id"])]
    exclusions += list(v2.get("control_exclusions", []))

    curves, long_rows = {}, []
    for mid, d in v2["details"].items():
        rec, crv, prof = d["recovery"], d["curve"], d["profile"]
        t = np.asarray(d["t_s"], float)
        f_fit = (_recovery_model(t, rec["F0"], rec["Finf"], rec["tau_s"]) if rec.get("success") else np.full_like(t, np.nan))
        k = kang["curves"].get(mid)
        curves[mid] = {
            "t_s": t, "pre_t_s": np.asarray(d["pre_t_s"], float), "folder": d["folder"], "mpp_um": d["mpp_um"],
            "F_norm": np.asarray(crv["F_norm"], float), "F_roi": np.asarray(crv["F_roi"], float),
            "F_ref": np.asarray(crv["F_ref"], float), "F_roi_pre": float(crv["F_roi_pre"]),
            "F_ref_pre": float(crv["F_ref_pre"]), "n_roi_px": crv["n_roi_px"], "n_ref_px": crv["n_ref_px"],
            "ref_inner_um": crv["ref_inner_um"],
            "recovery_fit": dict(rec), "F_fit": f_fit,
            "profile_r_um": np.asarray(prof["bins_r_um"], float), "profile_centre_px": prof["centre"],
            "profile_frames": prof["frames"], "profile_fit": {k_: v for k_, v in prof.items()
                                                             if k_ not in ("frames", "bins_r_um", "bins_counts")},
            "propagation": d["propagation"],
            "kang2012": None if k is None else {kk: np.asarray(vv, float) for kk, vv in k.items()},
        }
        if k is not None:
            ki = kang_in["data"][mid]
            if not np.allclose(ki["pre_t_s"], d["pre_t_s"]):
                raise ValueError(f"{mid}: pre-bleach time axes of frap_pyfrap_inputs.pkl and the v2 cache differ")
            f_roi_pre = np.asarray(ki["F_roi_pre"], float)
            curves[mid]["kang2012"]["pre_t_s"] = np.asarray(ki["pre_t_s"], float)
            curves[mid]["kang2012"]["F_pre"] = kang_curve(f_roi_pre, float(np.mean(f_roi_pre)),
                                                          float(crv["F_ref_pre"]), float(crv["F_ref_pre"]))
        f_kang = np.full_like(t, np.nan)
        if k is not None:
            if len(k["t_s"]) != len(t) or not np.allclose(k["t_s"], t):
                raise ValueError(f"{mid}: Kang time axis differs from the v2 time axis")
            f_kang = np.asarray(k["F"], float)
        long_rows.append(pd.DataFrame({"measurement_id": mid, "t_s": t, "F_norm": curves[mid]["F_norm"],
                                       "F_fit_exponential": f_fit, "F_kang2012": f_kang}))

    control_curves = {mid: {"t_s": np.asarray(d["t_s"], float), **{k: v for k, v in d["curve"].items()},
                            "folder": d["folder"]} for mid, d in v2["control_details"].items()}

    row = res.loc[res["measurement_id"] == IMAGE_SERIES_ID].iloc[0]
    folder = Path(v2["config"]["data_root"]) / row["file"]
    data = _read(C.PKL["roh_frap"])
    if data["measurement_id"] != IMAGE_SERIES_ID or Path(data["source"]) != folder:
        raise ValueError(f"{C.PKL['roh_frap']} holds {data['measurement_id']} ({data['source']}), expected "
                         f"{IMAGE_SERIES_ID} ({folder}); run rohdaten_einlesen.py")
    image_series = {
        "measurement_id": IMAGE_SERIES_ID, "folder": str(folder), "mpp_um": float(data["mpp_um"]),
        "pre": np.asarray(data["pre"]), "post": np.asarray(data["post"]),
        "pre_t_s": np.asarray(data["pre_t_s"], float), "post_t_s": np.asarray(data["post_t_s"], float),
        "n_pre_frames": len(data["pre"]), "n_post_frames": len(data["post"]),
        "profile_centre_px": curves[IMAGE_SERIES_ID]["profile_centre_px"],
        "selection": "E029 A (user, 2026-10-22): QC-passed gel measurement with the largest bleach depth K0",
    }
    if len(data["post"]) != len(curves[IMAGE_SERIES_ID]["t_s"]) or not np.allclose(
            image_series["post_t_s"], curves[IMAGE_SERIES_ID]["t_s"]):
        raise ValueError(f"{IMAGE_SERIES_ID}: {len(data['post'])} post-bleach frames on disk, "
                         f"{len(curves[IMAGE_SERIES_ID]['t_s'])} in the cache")

    out = {
        "created": datetime.now(), "sources": [str(FRAP_V2_CACHE), str(FRAP_KANG_CACHE), str(FRAP_KANG_INPUTS),
                                               str(C.PKL["roh_frap"]), str(folder)],
        "measurements": measurements, "curves": curves, "controls": v2["controls"], "control_curves": control_curves,
        "control_exclusions": v2.get("control_exclusions", []), "summary_v2": v2["summary"],
        "summary_kang": kang["summary"], "ratios_v2": v2["ratios"], "loo_v2": v2["loo"],
        "synthetic_v2": v2["synthetic"], "config_v2": v2["config"], "bleach_site_controls": v2["bleach_site"],
        "image_series": image_series,
    }
    _dump(out, C.PKL["frap"])
    pk = C.folder("pkl")
    C.write_data(measurements, pk / "frap_messwerte",
                 "FRAP: fit values and QC of every measurement (frap_analysis_v2 + kang2012_ = frap_kang_analysis)",
                 notes=(f"Sources: {FRAP_V2_CACHE}; {FRAP_KANG_CACHE}.",))
    C.write_data(pd.concat(long_rows, ignore_index=True), pk / "frap_recovery_kurven",
                 "FRAP: recovery curves of every measurement (post-bleach frames)",
                 notes=("F_norm: double-normalised curve (frap_analysis_v2); F_fit_exponential: cached exponential fit "
                        "evaluated at t; F_kang2012: Kang curve in the drift-tracked nominal ROI (frap_kang_analysis).",))
    C.write_exclusions(exclusions, pk / "frap_daten_exclusions", "FRAP data: measurements not in every source")
    print(f"FRAP: {len(measurements)} measurements, {len(control_curves)} control(s) loaded; "
          f"image series {IMAGE_SERIES_ID}: {image_series['n_pre_frames']} pre, {image_series['n_post_frames']} post frames")


# ── Rheology ───────────────────────────────────────────────────────────────────

def rheology() -> None:
    from hydro_analysis.Rheology import rheo_hyd20_key_figures as KF

    cache = _read(RHEO_CACHE)
    if cache["config"]["stats_exclude_qc_codes"] != ("axial_force", "presheared", "cracks", "group_outlier"):
        raise ValueError(f"{RHEO_CACHE} uses QC codes {cache['config']['stats_exclude_qc_codes']}, not those of E025.")
    runs = KF.run_table(cache, [])
    in_stats = runs.set_index("run")[f"in statistics ({KF.SELECTION})"]
    fs = cache["tables"]["frequency_sweep_summary"].copy()
    fs["in_statistics"] = fs["run"].map(in_stats).astype(bool)
    fs["file"] = fs["run"].map(lambda r: cache["metadata"][r]["file"])
    specimens = cache["tables"]["stability_specimen_level"]
    specimens = specimens[specimens["selection"] == KF.SELECTION]
    fs_spec = specimens[specimens["sweep_type"] == "frequency_sweep"].dropna(subset=["Gp_rep_Pa"])
    pool = fs_spec[fs_spec["age_d"] < KF.POOL_MAX_AGE_D]
    mesh_table, mesh_pooled = KF.mesh_size_tables(pool)

    exclusions = []
    for r in fs.itertuples():
        if not r.in_statistics:
            exclusions.append(dict(file=r.file, step=f"run selection {KF.SELECTION} (E008, E025)",
                                   parameter="QC status FAIL or codes axial_force, presheared, cracks, group_outlier",
                                   n_before=1, n_after=0, reason=f"{r.run}: {r.qc_status}: {r.qc_codes}"))
        elif not np.isfinite(r.Gp_rep_Pa):
            exclusions.append(dict(file=r.file, step="G' at 0.5 Hz", parameter="Gp_rep_Pa", n_before=1, n_after=0,
                                   reason=f"{r.run}: no representative G'"))
    out = {"created": datetime.now(), "source": str(RHEO_CACHE), "selection": KF.SELECTION,
           "frequency_sweeps": fs, "specimens_qc_filtered": specimens, "mesh_size_table": mesh_table,
           "mesh_pooled": mesh_pooled, "pool_max_age_d": KF.POOL_MAX_AGE_D, "config": cache["config"]}
    _dump(out, C.PKL["rheo"])
    C.write_exclusions(exclusions, C.folder("pkl") / "rheologie_daten_exclusions",
                       f"Rheology data: frequency sweeps not in {KF.SELECTION}")
    n_in = int((fs["in_statistics"] & fs["Gp_rep_Pa"].notna()).sum())
    print(f"Rheology: {len(fs)} frequency sweeps, {n_in} in {KF.SELECTION} with G'; pooled mesh size "
          f"{mesh_pooled['mean']:.2f} +- {mesh_pooled['ci_half']:.2f} nm (N = {mesh_pooled['N']})")


# ── FluidFM ────────────────────────────────────────────────────────────────────

def fluidfm() -> None:
    raw = _read(C.PKL["roh_fluidfm"])
    curves, exclusions = raw["curves"], list(raw["files_not_read"])
    out = {"created": datetime.now(), "source": raw["source"], "raw_import": str(C.PKL["roh_fluidfm"]), "curves": curves,
           "units": {"sep_nm": "nm", "force_nN": "nN"},
           "note": "raw exported separation and force; hydrogel files: SepCPH columns (indentation), glass: Sep"}
    _dump(out, C.PKL["fluidfm"])
    C.write_exclusions(exclusions, C.folder("pkl") / "fluidfm_daten_exclusions", "FluidFM data: files not read")
    print(f"FluidFM: {len(curves)} curves, {len(exclusions)} files not read; "
          + ", ".join(f"{k[0]}/{k[1]}: " + "/".join(str(len(s)) for s in v['segments'].values())
                      for k, v in curves.items()))


# ── Zeta potential, 5 µm particles ─────────────────────────────────────────────

def zeta_5um() -> None:
    import re
    raw = _read(C.PKL["roh_zeta5"])
    df, exclusions = raw["records"].copy(), list(raw["files_not_read"])
    n_files = len(raw["files_read"]) + len(raw["files_not_read"])

    def coating(name: str) -> str:
        hits = [c for c, pat in ZETA_COATING_PATTERNS.items() if re.search(pat, name.strip())]
        if len(hits) != 1:
            raise ValueError(f"Measurement name {name!r}: coating not identifiable ({hits})")
        return hits[0]

    df["name"] = df["name"].str.replace("�", "µ", regex=False)
    df["coating"] = df["name"].map(coating)
    df["date"] = pd.to_datetime(df["start_local"]).dt.date.astype(str)
    df = df.sort_values(["coating", "start_local"]).reset_index(drop=True)
    for r in df[df["mode"] != "zeta"].itertuples():
        exclusions.append(dict(file=f"{r.source_file} [{r.source_part}]", step="measurement mode", parameter="mode",
                               n_before=1, n_after=0, reason=f"'{r.name}' {r.start_local}: {r.mode} measurement, "
                                                             "kept in the pickle, not a zeta potential"))
    zeta = df[df["mode"] == "zeta"]
    cols = ["coating", "date", "start_local", "name", "zeta_mV", "conductivity_mS_cm", "T_C", "solvent_model",
            "processed_runs", "transmittance_pct", "source_file", "source_part"]
    out = {"created": datetime.now(), "source": raw["source"], "raw_import": str(C.PKL["roh_zeta5"]),
           "measurements": df, "zeta": zeta[cols],
           "note": "User 2026-12-08: the user suspects this measurement to be faulty. Values are instrument results "
                   "per measurement, unchanged."}
    _dump(out, C.PKL["zeta5"])
    pk = C.folder("pkl")
    C.write_data(zeta[cols].drop(columns=["source_part"]), pk / "zeta_5um_daten",
                 "Zeta potential of the 5 µm particles (Kalliope .apkw, Nov 2024), every measurement",
                 notes=(f"Source: {raw['source']} (via {C.PKL['roh_zeta5'].name}). Instrument values, no averaging and no exclusion. "
                        "The user suspects this measurement to be faulty (2026-12-08).",))
    C.write_exclusions(exclusions, pk / "zeta_5um_daten_exclusions", "Zeta 5 µm data: files and measurements not used")
    print(f"Zeta 5 µm: {n_files} files, {len(df)} measurements in .apkw, {len(zeta)} zeta ("
          + ", ".join(f"{c} {n}" for c, n in zeta.groupby("coating").size().items()) + ")")


# ── SPT D_eff/D0 (Amsden figure) ───────────────────────────────────────────────

def spt_amsden() -> None:
    from hydro_analysis.core.io import get_dls_reference_maps, get_dls_sizes
    from hydro_analysis.MSD_Trackmate.MSD_Deff_over_D0_vs_Size_20mg_WeightedAvg import _ratio_with_error

    averages = _read(SPT_V1_CACHE)
    dls_sizes, maps = get_dls_sizes(), get_dls_reference_maps()
    rows, exclusions = [], []
    for size in sorted(averages):
        fit = averages[size].get("fit_results_MSD") or {}
        d_eff, d_eff_err = fit.get("D_um2_per_s"), fit.get("D_error")
        d0, d0_err = maps["dls_D_um2_per_s"].get(size), maps["dls_D_err_um2_per_s"].get(size, 0.0)
        if d_eff is None or d0 is None or not np.isfinite(d_eff) or not np.isfinite(d0) or d0 == 0:
            exclusions.append(dict(file=f"size {size:g} nm", step="ratio", parameter="D_eff and D0 required",
                                   n_before=1, n_after=0, reason="D_eff or DLS D0 missing"))
            continue
        ratio, ratio_err = _ratio_with_error(d_eff, d0, d_eff_err or 0.0, d0_err)
        rows.append({"nominal_size_nm": size,
                     "dls_diameter_nm": float(dls_sizes.get(size, maps["size_override_nm"].get(size, size))),
                     "D_eff_um2_s": d_eff, "D_eff_err_um2_s": d_eff_err, "D0_dls_um2_s": d0, "D0_dls_err_um2_s": d0_err,
                     "deff_over_d0": ratio, "deff_over_d0_err": ratio_err, "n_files": averages[size].get("n_files"),
                     "n_tracks_weight": averages[size].get("n_particles_pooled")})
    table = pd.DataFrame(rows)
    _dump({"created": datetime.now(), "source": str(SPT_V1_CACHE), "ratios": table,
           "note": "fit MSD = 4 D tau^n (V1, E047); ratio and error as MSD_Deff_over_D0_vs_Size_20mg_Amsden.main"},
          C.PKL["spt_amsden"])
    pk = C.folder("pkl")
    C.write_data(table, pk / "spt_amsden_daten", "SPT D_eff/D0 per particle size (20 mg/mL, fit MSD = 4 D tau^n)",
                 notes=(f"Source: {SPT_V1_CACHE}.",))
    C.write_exclusions(exclusions, pk / "spt_amsden_daten_exclusions", "SPT Amsden data: sizes not used")
    print(f"SPT: {len(table)} sizes with D_eff/D0 ({', '.join(f'{s:g}' for s in table['nominal_size_nm'])} nm nominal)")


def spt() -> None:
    from hydro_analysis.core.io import get_dls_labels, get_dls_reference_maps, get_dls_sizes, parse_chamber_day_repeat

    rows, curves, tracks = [], {}, {}
    v3_by_name = {m: {r["base_name"]: r for r in _read(SPT_SOURCES[(m, "v3")]).values()} for m in ("buffer", "hydrogel")}
    labels = get_dls_labels()
    for medium in ("buffer", "hydrogel"):
        for xml, r in _read(SPT_SOURCES[(medium, "v1")]).items():
            fit = r["fit_results_MSD"]
            if fit is None:
                raise ValueError(f"{xml}: no fit_results_MSD in the V1 cache")
            key = (medium, r["base_name"])
            if key in curves:
                raise ValueError(f"{medium}: file name {r['base_name']} occurs twice")
            row = {"medium": medium, "file": r["base_name"], "xml_path": xml, "size_nominal_nm": float(r["particle_size_nm"]),
                   "label_dls_nm": labels[float(r["particle_size_nm"])], "mpp_um": r["mpp"], "fps": r["fps"],
                   "exposure_ms": r["exposure_ms"], "num_frames": r["num_frames"], "num_tracks": r["num_tracks"],
                   "num_tracks_fit": r["num_tracks_fit"], "drift_subtracted": r["drift_subtracted"],
                   "D_v1_um2_s": fit["D_um2_per_s"], "D_v1_err": fit["D_error"], "n_v1": fit["exponent"],
                   "n_v1_err": fit["exponent_error"], "model_v1": fit["model"], "tif_path": r.get("tif_path")}
            if medium == "hydrogel":
                meta = parse_chamber_day_repeat(r["base_name"])
                if meta["chamber"] is None:
                    raise ValueError(f"{r['base_name']}: no chamber token, loading group unknown")
                row.update({"chamber": meta["chamber"], "day": meta["day"], "repeat": meta["repeat"],
                            "group": meta["chamber"][0]})
            r3 = v3_by_name[medium].get(r["base_name"])
            if r3 is None:
                raise ValueError(f"{medium} {r['base_name']}: in the V1 cache, not in the V3 cache")
            f3 = r3["fit_results_MSD"]
            row.update({"D_v3_um2_s": f3["D_um2_per_s"], "D_v3_err": f3["D_error"], "n_v3": f3["exponent"],
                        "n_v3_err": f3["exponent_error"], "sigma_v3_nm": f3["sigma_loc_nm"], "model_v3": f3["model"],
                        "num_tracks_fit_v3": r3["num_tracks_fit"]})
            rows.append(row)
            curves[key] = {"imsd": fit["imsd"], "emsd": fit["emsd"], "fit_points": fit["fit_points"],
                           "emsd_v3": f3["emsd"], "fit_points_v3": f3["fit_points"]}
            tracks[key] = r["tracks_df"]
    files = pd.DataFrame(rows)
    for m in ("buffer", "hydrogel"):
        if len(v3_by_name[m]) != int((files["medium"] == m).sum()):
            raise ValueError(f"V1 and V3 {m} caches hold different files")

    track_fits = pd.concat([_read_frame(SPT_TRACK_FITS[m]).assign(medium=m) for m in SPT_TRACK_FITS], ignore_index=True)
    track_fits = track_fits.rename(columns={"base_name": "file"})
    unknown = set(zip(track_fits["medium"], track_fits["file"])) - set(curves)
    if unknown:
        raise ValueError(f"Per-track fits of files that are not in the V1 caches: {sorted(unknown)[:5]}")
    size_results = {key: _read(path) for key, path in SPT_SIZE_RESULTS.items()}
    upstream = {name: pd.read_csv(path, encoding="utf-8-sig") for name, path in SPT_UPSTREAM_EXCLUSIONS.items()}
    maps = get_dls_reference_maps()
    dls = {"diameter_nm": get_dls_sizes(), "labels": labels, **maps}
    roh = _read(C.PKL["roh_spt"])
    frames = roh["films"]
    for key in frames:
        if key not in curves:
            raise ValueError(f"{C.PKL['roh_spt']}: film {key} is not in the V1 caches")

    out = {"created": datetime.now(), "sources": {**{f"{k[0]} {k[1]}": str(v) for k, v in SPT_SOURCES.items()},
                                                  **{f"track fits {k}": str(v) for k, v in SPT_TRACK_FITS.items()},
                                                  **{f"size results {k[0]} {k[1]}": str(v) for k, v in SPT_SIZE_RESULTS.items()},
                                                  **{k: str(v) for k, v in SPT_UPSTREAM_EXCLUSIONS.items()},
                                                  "frames": str(C.PKL["roh_spt"])},
           "files": files, "curves": curves, "tracks": tracks, "track_fits": track_fits,
           "size_results": size_results, "dls": dls, "upstream_exclusions": upstream, "frames": frames,
           "frame_selection": roh["selection"]}
    _dump(out, C.PKL["spt"])
    pk = C.folder("pkl")
    C.write_data(files.drop(columns=["xml_path", "tif_path"]), pk / "spt_dateien",
                 "SPT: analysed films, per-file fits MSD (v1) and MSD + loc. error (v3)",
                 notes=("Sources: " + "; ".join(str(v) for v in SPT_SOURCES.values()) + ".",
                        "group: first letter of the chamber token (user 2026-12-09: A = surface loading, B = injection).",
                        "v1 = MSD (4 D tau^n), v3 = MSD + loc. error (4 D tau^n + 4 sigma^2), user 2026-12-09.",
                        "xml_path and tif_path: in spt_dateien_pfade.csv."))
    C.write_csv(files[["medium", "file", "xml_path", "tif_path"]], pk / "spt_dateien_pfade")
    excl = []
    for name, table in upstream.items():
        for r in table.itertuples(index=False):
            excl.append(dict(file=r.file, step=f"upstream ({name}): {r.step}", parameter=r.parameter,
                             n_before=r.n_before, n_after=r.n_after, reason=r.reason))
    C.write_exclusions(excl, pk / "spt_daten_exclusions", "SPT data: exclusions of the pipeline, copied unchanged")
    n = files.groupby(["medium", "size_nominal_nm"]).agg(films=("file", "size"), tracks_fit=("num_tracks_fit", "sum"))
    print("SPT: " + "; ".join(f"{m} {s:g} nm: {r.films} films, {r.tracks_fit} tracks" for (m, s), r in n.iterrows())
          + f"; per-track fits {len(track_fits)}; upstream exclusion rows {len(excl)}")


def _read_frame(path: Path) -> pd.DataFrame:
    obj = _read(path)
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"{path}: expected a DataFrame, got {type(obj).__name__}")
    return obj


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frap()
    rheology()
    fluidfm()
    zeta_5um()
    spt_amsden()
    spt()


if __name__ == "__main__":
    main()
