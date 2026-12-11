"""
Grafiken_Data, raw import stage (user, 2026-12-09: "Die älteren Abschnitte zu FRAP, FluidFM oder Zetapotenzial sollen
auch gepickelte Dateien speichern und die [Abbildungen] erstellenden Pythons einlesen"). The only script of
grafiken_data that opens raw files; all of them are read-only, nothing is changed, filtered or averaged here. Every
other script of the folder (daten_pickeln.py and the abb_*.py figure scripts) reads only pkl or csv files.

Writes one pickle per source to 00_Daten_pkl/roh (keys roh_* of _common.PKL), each with the list of files read and
the files not read (logged by daten_pickeln.py next to the topic pickles):
  frap_bildserie_roh.pkl  all raw frames of the FRAP measurement IMAGE_SERIES_ID (E029 A), read with
      frap_analysis_v2.load_measurement: "pre" and "post" stacks (frames, rows, cols, 8-bit green channel), time axes
      and pixel size. The measurement folder is taken from FRAP/cache/frap_v2_phase1.pkl (config data_root and the
      file column of the result table).
  fluidfm_roh.pkl  the force curves (approach "Ex", retract "Re") of afm_force_distance_curve.CATEGORIES on hydrogel and
      glass, read from FLUIDFM_DIR with afm_force_distance_curve.load_segments (nm, nN, no baseline correction, no
      binning); the byte-identical copies FLUIDFM_COPIES and other .txt files are listed as not read.
  zeta_5um_roh.pkl  every record of every Kalliope project (.apkw) in ZETA_DIR, read with
      litesizer_measurement_inventory.read_apkw; .xlsx exports, .xps reports, backups and Office lock files are listed
      as not read.
  spt_bilder_roh.pkl  for the demonstration of the trajectory figure (E074, user 2026-12-09/10: tracks on the film
      frame) the frames demo_frame-1, demo_frame, demo_frame+1 of the four films _spt.TRAJECTORY_FILMS, unchanged (TIFF
      read with trajectory_plotter.load_tiff_stack). demo_frame and the 30 x 20 µm excerpt come from
      _spt.demo_window (5 tracks with D near the film median, E075 B); the comparison frame (_spt.frame_most_tracks)
      is stored as a number. tracks_df from MSD_Trackmate/cache/uncorrected_powerlaw/msd_d0_results.pkl and
      msd_20mg_files.pkl, per-track D from track_length_bias_d0.pkl and track_length_bias_20mg.pkl, tif path = tif_path
      of the cached result dict. The figure script recomputes both selections from spt_daten.pkl and stops if they
      differ.
Consumer: daten_pickeln.py (frap, fluidfm, zeta_5um, spt). Run this script first, then daten_pickeln.py.
"""
from __future__ import annotations

import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[1]
FRAP_V2_CACHE = REPO / "FRAP" / "cache" / "frap_v2_phase1.pkl"
IMAGE_SERIES_ID = "gel_B1_1"   # decided by user, 2026-10-22 (E029 A): QC-passed gel measurement with the largest K0
FLUIDFM_DIR = Path(r"E:\Daten Promotion Sicherung\FluidFM")   # raw files moved here from "Daten Agnes" (folder of
                                                              # afm_force_distance_curve.DATA_DIR no longer exists)
FLUIDFM_COPIES = ["Kontrolle bare 2.txt", "Kontrolle BSA 2.txt", "Kontrolle PEG 2.txt", "peg-mod_2.txt"]
ZETA_DIR = Path(r"E:\Daten Promotion Sicherung\Zeta Potential")   # 5 µm particles, Nov 2024
SPT_CACHE = REPO / "MSD_Trackmate" / "cache" / "uncorrected_powerlaw"
SPT_FILES = {"buffer": SPT_CACHE / "msd_d0_results.pkl", "hydrogel": SPT_CACHE / "msd_20mg_files.pkl"}
SPT_TRACK_FITS = {"buffer": SPT_CACHE / "track_length_bias_d0.pkl", "hydrogel": SPT_CACHE / "track_length_bias_20mg.pkl"}


def _read(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the compute script named in its docstring first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _dump(obj: dict, key: str) -> None:
    path = C.PKL[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"created": datetime.now(), **obj}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  pickle {path}")


def frap_image_series() -> None:
    from hydro_analysis.FRAP.frap_analysis_v2 import load_measurement

    v2 = _read(FRAP_V2_CACHE)
    res = v2["results"]
    row = res.loc[res["measurement_id"] == IMAGE_SERIES_ID]
    if len(row) != 1:
        raise ValueError(f"{IMAGE_SERIES_ID}: {len(row)} rows in {FRAP_V2_CACHE}")
    folder = Path(v2["config"]["data_root"]) / row.iloc[0]["file"]
    data = load_measurement(folder)
    _dump({"source": str(folder), "measurement_id": IMAGE_SERIES_ID, "mpp_um": float(data["mpp_um"]),
           "pre": np.asarray(data["pre"]), "post": np.asarray(data["post"]),
           "pre_t_s": np.asarray(data["pre_t_s"], float), "post_t_s": np.asarray(data["post_t_s"], float),
           "files_read": [str(folder)], "files_not_read": []}, "roh_frap")
    print(f"FRAP {IMAGE_SERIES_ID}: {len(data['pre'])} pre, {len(data['post'])} post frames from {folder}")


def fluidfm() -> None:
    from hydro_analysis.AFM_Agnes.afm_force_distance_curve import CATEGORIES, load_segments

    on_disk = sorted(p.name for p in FLUIDFM_DIR.glob("*.txt"))
    curves = {}
    for cat, c in CATEGORIES.items():
        for surface in ("hydrogel", "glass"):
            path = FLUIDFM_DIR / c[surface]
            if not path.is_file():
                raise FileNotFoundError(f"{path} (category {cat}, {surface}) not found")
            curves[(cat, surface)] = {"file": str(path), "label": c["label"], "segments": load_segments(path)}
    used = {Path(v["file"]).name for v in curves.values()}
    not_read = [dict(file=str(FLUIDFM_DIR / name), step="file selection", parameter="CATEGORIES", n_before=1, n_after=0,
                     reason=("byte-identical copy of the measurement with suffix 1, not read (as afm_force_distance_curve.py)"
                             if name in FLUIDFM_COPIES else "not a force-curve export of CATEGORIES (not read)"))
                for name in on_disk if name not in used]
    _dump({"source": str(FLUIDFM_DIR), "curves": curves, "units": {"sep_nm": "nm", "force_nN": "nN"},
           "files_read": sorted(v["file"] for v in curves.values()), "files_not_read": not_read}, "roh_fluidfm")
    print(f"FluidFM: {len(curves)} of {len(on_disk)} .txt files read")


def zeta_5um() -> None:
    import pandas as pd
    from hydro_analysis.Litesizer.litesizer_measurement_inventory import read_apkw

    files = sorted(x for x in ZETA_DIR.rglob("*") if x.is_file())
    frames, not_read, read = [], [], []
    for path in files:
        rel = str(path.relative_to(ZETA_DIR))
        if path.suffix != ".apkw":
            kind = {".xlsx": "export", ".xps": "report", ".backup": "backup copy of the .apkw"}.get(path.suffix, "file")
            if path.name.startswith("~$"):
                kind = "Office lock file"
            not_read.append(dict(file=rel, step="file selection", parameter="*.apkw", n_before=1, n_after=0,
                                 reason=f"{kind}; the measurements are read from the .apkw projects"))
            continue
        records, _ = read_apkw(path)
        frames.append(pd.DataFrame(records))
        read.append(rel)
    records = pd.concat(frames, ignore_index=True)
    _dump({"source": str(ZETA_DIR), "records": records, "files_read": read, "files_not_read": not_read}, "roh_zeta5")
    print(f"Zeta 5 µm: {len(read)} .apkw of {len(files)} files, {len(records)} records")


def spt_frames() -> None:
    from hydro_analysis.Trajectory.trajectory_plotter import TRACK_HISTORY_SECONDS, _history_frames_from_fps, load_tiff_stack

    cached = {m: {r["base_name"]: r for r in _read(p).values()} for m, p in SPT_FILES.items()}
    fits = {m: _read(p) for m, p in SPT_TRACK_FITS.items()}
    out, read = {}, []
    for (size, medium), film in S.TRAJECTORY_FILMS.items():
        r = cached[medium][film]
        f = fits[medium]
        ff = f[f["base_name"] == film]
        frame, n_present = S.frame_most_tracks(r["tracks_df"], ff["particle_id"])
        d_map = dict(zip(ff["particle_id"], ff["D_um2_per_s"]))
        tif = r.get("tif_path")
        if not tif or not Path(tif).is_file():
            raise FileNotFoundError(f"{film}: tif_path {tif!r} of the cached result dict not found")
        stack = load_tiff_stack(Path(tif))
        if stack.shape[0] != r["num_frames"]:
            raise ValueError(f"{film}: {stack.shape[0]} frames in {tif}, num_frames {r['num_frames']} in the cache")
        demo = S.demo_window(r["tracks_df"], d_map, float(r["mpp"]),
                             _history_frames_from_fps(r["fps"], TRACK_HISTORY_SECONDS), stack.shape[1:],
                             S.DEMO_WINDOW_UM, S.DEMO_N, S.DEMO_STEP_UM)
        lo, hi = max(demo["frame"] - 1, 0), min(demo["frame"] + 2, stack.shape[0])
        out[(medium, film)] = {"tif_path": str(tif), "frame": frame, "n_tracks_present": n_present, "demo": demo,
                               "frame_indices": list(range(lo, hi)), "frames": np.array(stack[lo:hi]),
                               "stack_shape": tuple(stack.shape), "dtype": str(stack.dtype)}
        read.append(str(tif))
        print(f"SPT {medium} {film}: comparison frame {frame} ({n_present} fitted tracks); demonstration frame "
              f"{demo['frame']}, window at {demo['x0_um']:g}, {demo['y0_um']:g} µm, tracks {demo['particles']}; "
              f"frames {lo}-{hi - 1} of {stack.shape[0]}, {stack.shape[1]} x {stack.shape[2]} px")
        del stack
    _dump({"sources": {k: str(v) for k, v in {**SPT_FILES, **SPT_TRACK_FITS}.items()}, "films": out,
           "selection": "comparison: frame with the most fitted tracks (user 2026-12-09); demonstration: "
                        "_spt.demo_window (30 x 20 µm, 5 tracks, D near the film median, E075 B), frames +-1",
           "files_read": read, "files_not_read": []}, "roh_spt")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frap_image_series()
    fluidfm()
    zeta_5um()
    spt_frames()


if __name__ == "__main__":
    main()
