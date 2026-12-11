"""
Grafiken_Data, display helpers shared by the SPT figure scripts abb_spt*.py (user, 2026-12-09). No loading of raw
data, no fitting, no filtering: labels, colours and small lookups on the content of 00_Daten_pkl/spt_daten.pkl
(daten_pickeln.spt).

Colours (Styleguide_Figures_Dissertation.md section 11): every particle size has its fixed colour pair
Correlations.SIZE_COLORS (imported, not copied); buffer in the base colour, hydrogel in the dark colour, filled
hydrogel areas cross-hatched (HYDROGEL_HATCH, edge hydrogel_hatch_edge, user 2026-10-27). Size labels are the DLS
labels of core.io.get_dls_labels (35/50/100/240/560/1370 nm), stored in spt_daten.pkl.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hydro_analysis.MSD_Trackmate.MSD_per_file_publication import _DASH_THEORY, _add_log_minor_ticks
from hydro_analysis.MSD_Trackmate.Validation_Claude.Correlations import (
    HYDROGEL_HATCH, HYDROGEL_HATCH_LINEWIDTH, SIZE_COLORS, hydrogel_hatch_edge,
)

# ── Configuration ──────────────────────────────────────────────────────────────
MEDIA = ("buffer", "hydrogel")
MEDIUM_LABEL = {"buffer": "Buffer", "hydrogel": "Hydrogel 20 mg/mL"}
GROUP_LABEL = {"A": "Surface loading", "B": "Injection"}   # user, 2026-12-09: chamber A = on top, B = injection
HYDROGEL_SIZES = (20.0, 50.0)                              # nominal sizes measured in the hydrogel (35 and 50 nm DLS)
METHOD_LABEL = {"v1": "MSD", "v3": "MSD + loc. error"}     # user, 2026-12-09: V1 = "MSD", V3 = "MSD plus loc error"
TRAJECTORY_FILMS = {   # E074 (user, 2026-12-09): films as proposed; 50 nm the dissertation films, 35 nm most fitted tracks
    (20.0, "buffer"): "20 nm water_4_Tracks.xml",
    (20.0, "hydrogel"): "20nm_1d_B3_04_Tracks.xml",
    (50.0, "buffer"): "50 nm water_04_Tracks.xml",
    (50.0, "hydrogel"): "50 nm B2_1d_01_processed_Tracks.xml",
}
DEMO_N = 5                       # user, 2026-12-09 (E074): five trajectories in the demonstration
DEMO_WINDOW_UM = (30.0, 20.0)    # user, 2026-12-10: excerpt of 30 x 20 µm with 5 particles
DEMO_STEP_UM = 1.0               # set by Claude: grid of the window search
DASH_THEORY = _DASH_THEORY
add_log_minor_ticks = _add_log_minor_ticks
__all__ = ["HYDROGEL_HATCH", "HYDROGEL_HATCH_LINEWIDTH", "hydrogel_hatch_edge"]


def colors(medium: str, size_nm: float) -> tuple[str, str]:
    """(face, line) colour of a medium and size: buffer (base, dark), hydrogel (dark, dark)."""
    base, dark = SIZE_COLORS[float(size_nm)]
    return (base, dark) if medium == "buffer" else (dark, dark)


def size_label(data: dict, size_nm: float) -> str:
    return f"{data['dls']['labels'][float(size_nm)]} nm"


def d0_dls(data: dict, size_nm: float) -> float:
    """DLS diffusion coefficient of a size (µm² s⁻¹); a missing value stops the script (no fallback)."""
    value = data["dls"]["dls_D_um2_per_s"].get(float(size_nm))
    if value is None or not np.isfinite(value):
        raise ValueError(f"No DLS D0 for {size_nm:g} nm in spt_daten.pkl")
    return float(value)


def film_name(file: str) -> str:
    """Film name for labels: the TrackMate file name without '_Tracks.xml'."""
    return file.replace("_Tracks.xml", "")


def films(data: dict, medium: str, size_nm: float) -> pd.DataFrame:
    f = data["files"]
    out = f[(f["medium"] == medium) & (f["size_nominal_nm"] == float(size_nm))].sort_values("file")
    if out.empty:
        raise ValueError(f"No {medium} film of {size_nm:g} nm in spt_daten.pkl")
    return out


def track_fits(data: dict, medium: str, size_nm: float | None = None) -> pd.DataFrame:
    t = data["track_fits"]
    t = t[t["medium"] == medium]
    return t if size_nm is None else t[t["particle_size_nm"] == float(size_nm)]


def frame_most_tracks(tracks_df: pd.DataFrame, particle_ids) -> tuple[int, int]:
    """Frame in which the most of the given tracks are present (user, 2026-12-09); ties: the earliest frame.
    Returns (frame, number of tracks present)."""
    t = tracks_df[tracks_df["particle"].isin(set(particle_ids))]
    if t.empty:
        raise ValueError("None of the given tracks is in tracks_df")
    counts = t.groupby("frame")["particle"].nunique()
    n_max = int(counts.max())
    return int(counts[counts == n_max].index.min()), n_max


def demo_window(tracks_df: pd.DataFrame, d_map: dict, mpp: float, history_frames: int, field_px: tuple,
                window_um: tuple, n_tracks: int, step_um: float) -> dict:
    """Excerpt for the demonstration of the trajectory figure (user, 2026-12-10: a window of window_um in which
    n_tracks particles are found, their past track shown, the frame below; E075 B: tracks with D near the median of
    the film).
    Candidates: every frame and every window position on a grid of step_um inside the field of view (field_px =
    (rows, cols)) that contains at least n_tracks tracks of d_map whose points of the history window
    [frame - history_frames, frame] (at least 2) all lie inside the window. Per candidate the n_tracks tracks with
    the smallest |log10 D - log10 median D| (median over all tracks of d_map) are taken, score = sum of these
    distances; the candidate with the smallest score is chosen, ties: earliest frame, then smallest y0, x0.
    The window drawn is then centred on the past tracks of the chosen tracks (clamped to the field of view), so that
    no track lies on the edge; x0_um_search, y0_um_search keep the grid position of the search.
    Returns frame, x0_um, y0_um, particles, score; raises if no candidate exists."""
    w_um, h_um = window_um
    rows, cols = field_px
    x0s = np.arange(0.0, cols * mpp - w_um + 1e-9, step_um)
    y0s = np.arange(0.0, rows * mpp - h_um + 1e-9, step_um)
    if len(x0s) == 0 or len(y0s) == 0:
        raise ValueError(f"window {window_um} µm larger than the field of view {cols * mpp:.1f} x {rows * mpp:.1f} µm")
    Y0, X0 = (a.ravel() for a in np.meshgrid(y0s, x0s, indexing="ij"))
    ids = [p for p in d_map if np.isfinite(d_map[p]) and d_map[p] > 0]
    log_med = np.log10(np.median([d_map[p] for p in ids]))
    t = tracks_df[tracks_df["particle"].isin(ids)].sort_values(["particle", "frame"])
    pts = {p: (g["frame"].to_numpy(), g["x"].to_numpy() * mpp, g["y"].to_numpy() * mpp) for p, g in t.groupby("particle")}
    best = None
    for frame, present in t.groupby("frame")["particle"]:
        boxes, cand = [], []
        for p in present:
            fr, x, y = pts[p]
            m = (fr >= frame - history_frames) & (fr <= frame)
            if m.sum() < 2:
                continue
            boxes.append((x[m].min(), x[m].max(), y[m].min(), y[m].max()))
            cand.append(p)
        if len(cand) < n_tracks:
            continue
        b = np.asarray(boxes)
        dist = np.abs(np.log10([d_map[p] for p in cand]) - log_med)
        inside = ((b[None, :, 0] >= X0[:, None]) & (b[None, :, 1] <= X0[:, None] + w_um)
                  & (b[None, :, 2] >= Y0[:, None]) & (b[None, :, 3] <= Y0[:, None] + h_um))
        for k in np.flatnonzero(inside.sum(axis=1) >= n_tracks):   # positions ordered by y0, then x0
            sel = np.flatnonzero(inside[k])
            chosen = sel[np.argsort(dist[sel], kind="stable")[:n_tracks]]
            score = float(dist[chosen].sum())
            if best is None or score < best["score"] - 1e-12:
                best = {"frame": int(frame), "x0_um": float(X0[k]), "y0_um": float(Y0[k]), "score": score,
                        "particles": sorted(int(cand[i]) for i in chosen), "box_um": b[chosen]}
    if best is None:
        raise ValueError(f"No frame with {n_tracks} tracks inside a {w_um:g} x {h_um:g} µm window")
    best["log10_median_D"] = float(log_med)
    # display: centre the window on the past tracks of the chosen tracks, inside the field (selection unchanged)
    box = best.pop("box_um")
    for key, lo, hi, size, field in (("x0_um", box[:, 0].min(), box[:, 1].max(), w_um, cols * mpp),
                                     ("y0_um", box[:, 2].min(), box[:, 3].max(), h_um, rows * mpp)):
        best[key + "_search"] = best[key]
        best[key] = float(min(max((lo + hi) / 2 - size / 2, 0.0), field - size))
    return best


def hatch_patch(patch, dark: str) -> None:
    """Cross-hatch a filled hydrogel area (style guide section 11)."""
    patch.set_hatch(HYDROGEL_HATCH)
    patch.set_edgecolor(hydrogel_hatch_edge(dark))
