"""
Grafiken_Data, SPT figure 1 (user, 2026-12-09): trajectories of 35 and 50 nm particles (DLS labels) in buffer and in
the hydrogel (20 mg/mL), coloured by their D on one scale in all panels.

E074 (user, 2026-12-09), two figures:
  abb_spt1_trajektorien.pdf             comparison hydrogel against buffer without film background (vector PDF);
  abb_spt1_trajektorien_demo_bild.png   demonstration: 5 trajectories per film in a 30 x 20 µm excerpt, their past
                                        track drawn over the film frame below (user, 2026-12-10; microscopy PNG,
                                        600 dpi).
Films: _spt.TRAJECTORY_FILMS (proposal accepted by the user: 50 nm the dissertation films, 35 nm the film with the most
fitted tracks). Selection c, time window: the frame with the most tracks that have a per-track fit
(_spt.frame_most_tracks, user 2026-12-09: "die mit den meisten Anzahl von Trajektorien"), every fitted track present
in that frame, drawn over the preceding TRACK_HISTORY_SECONDS (0.5 s) as in the repository renderer. Whole field of
view of the film (about 60 x 45 µm).
Rendering (user, 2026-12-09: "die richtige Trajektorien-Darstellung aus diesem Repo", colour map of the velocity
figures, not viridis): Trajectory/trajectory_plotter.py, imported and unchanged: render_tracks_on_ax (colour_mode
"velocity": jet of log10(1 + D) / log10(1 + D_MAX), D_MAX = 15, D above D_MAX drawn in the top colour; segments fade
from alpha_now to alpha_past over the history), highlight_current_particles (pink circle at the position in the
frame), render_frame_on_ax (grey, PowerNorm gamma 0.6, mean of frame - 1, frame, frame + 1 as average_frames) and
add_scalebar (5 µm); colour bar LogNorm(1, 1 + D_MAX) with the ticks of trajectory_plotter.save_comparison_grid.
Only line widths and font sizes are set here (LINEWIDTH, SCALEBAR_*) for the printed panel size.
D per track (colour): the per-track fit "MSD" 4 D tau^n over 6 lags (registry row "Per-track MSD fits"), passed as
d_map; the renderer's own step-size estimate is not used. Tracks without a per-track fit are not drawn.
Demonstration (user, 2026-12-10: "suche einen Ausschnitt, wo man 5 Partikel innerhalb eines Fensters von 30 x 20
Mikrometer findet und zeige ihre Spur in der Vergangenheit an und lege dann den Frame darunter"; E075 B: tracks with
D near the median of the film): _spt.demo_window with DEMO_WINDOW_UM = 30 x 20 µm, DEMO_N = 5, grid DEMO_STEP_UM =
1 µm: among all frames and window positions with at least 5 fitted tracks whose past track (the 0.5 s history of the
renderer, at least 2 points) lies completely inside the window, the 5 tracks with the smallest |log10 D - log10
median D of the film| and the candidate with the smallest sum of these distances (ties: earliest frame, then window
position); the window drawn is then centred on these five past tracks (inside the field of view, set by
Claude so that no track lies on the edge). The frame of that moment (mean of frame - 1, frame, frame + 1) lies below. Checked first on synthetic
tracks with a known answer (test_demo_window_synthetic).

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt): tracks_df (px, after the edge filter
E001 A), per-track fits, mpp, fps and the frames of rohdaten_einlesen.spt_frames ("frames"). The frame stored there
is recomputed and must agree.
Writes to 09_SPT_Trajektorien: abb_spt1_trajektorien.pdf (full width), abb_spt1_trajektorien_demo_bild.png (full
width, 600 dpi), _plotdaten_tracks.csv (every drawn point: film, particle, frame, x, y, D, colour value, figure),
_plotdaten_bild_<medium>_<label>nm.csv (the averaged background frame, counts), _daten.csv (one row per panel),
.json, _exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S
from hydro_analysis.Trajectory import trajectory_plotter as TP

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt1_trajektorien"
LINEWIDTH = 1.2                    # set by Claude for the printed panel size (renderer default 3.0 at 7 in)
SCALEBAR_THICKNESS_PX, SCALEBAR_FONT_PT = 3.0, 8.0
CBAR_TICKS = [0.4, 0.8, 2, 4, 8, 13]   # trajectory_plotter.save_comparison_grid
HEIGHT_IN = 5.0                    # set by Claude: 2 x 2 panels of 4:3 frames plus colour bar, full width
HEIGHT_DEMO_IN = 4.5               # set by Claude: 2 x 2 panels of 3:2 excerpts plus colour bar, full width


def test_demo_window_synthetic() -> None:
    """Known answer: 7 straight tracks in a 60 x 45 µm field (0.3 µm/px); in frames 20-29 five tracks with D close to
    the median lie within 30 x 20 µm, two outliers (D far from the median) lie elsewhere, and in frames 40-49 another
    group of five lies together whose D are further from the median. Expected: frame 21 (the earliest frame with
    two points in the history window of 5 frames; all later frames score the same) and the particles 0-4. Nothing
    is saved."""
    rows = []
    d = {0: 1.0, 1: 1.1, 2: 0.9, 3: 1.05, 4: 0.95, 5: 30.0, 6: 0.01, 7: 5.0, 8: 6.0, 9: 0.2, 10: 0.15, 11: 7.0}
    start = {0: (30, 30), 1: (40, 35), 2: (50, 40), 3: (35, 50), 4: (45, 55),   # px, inside 30 x 20 µm = 100 x 67 px
             5: (180, 130), 6: (10, 140), 7: (150, 20), 8: (160, 25), 9: (170, 30), 10: (155, 35), 11: (165, 40)}
    for pid, (x0, y0) in start.items():
        frames = range(20, 30) if pid < 7 else range(40, 50)
        for k, fr in enumerate(frames):
            rows.append({"particle": pid, "frame": fr, "x": x0 + 0.2 * k, "y": y0 + 0.1 * k})
    res = S.demo_window(pd.DataFrame(rows), d, 0.3, 5, (150, 200), (30.0, 20.0), 5, 1.0)
    ok = res["particles"] == [0, 1, 2, 3, 4] and res["frame"] == 21
    print(f"Synthetic check of demo_window: frame {res['frame']} (expected 21), particles {res['particles']} "
          f"(expected [0, 1, 2, 3, 4]), window at {res['x0_um']:g}, {res['y0_um']:g} µm -> {'passed' if ok else 'FAILED'}")
    if not ok:
        raise AssertionError("Synthetic check of _spt.demo_window failed")


def panel_data(data: dict, size: float, medium: str) -> dict:
    film = S.TRAJECTORY_FILMS[(size, medium)]
    files = data["files"].set_index(["medium", "file"])
    row = files.loc[(medium, film)]
    fits = S.track_fits(data, medium, size)
    fits = fits[fits["file"] == film].set_index("particle_id")
    tr = data["tracks"][(medium, film)]
    frame, n_present = S.frame_most_tracks(tr, fits.index)
    stored = data["frames"][(medium, film)]
    if stored["frame"] != frame:
        raise ValueError(f"{film}: frame {stored['frame']} in the raw import, {frame} recomputed")
    fitted = tr[tr["particle"].isin(fits.index)]
    present = set(fitted.loc[fitted["frame"] == frame, "particle"])
    fps, mpp = float(row["fps"]), float(row["mpp_um"])
    history = TP._history_frames_from_fps(fps, TP.TRACK_HISTORY_SECONDS)
    unfitted_present = set(tr.loc[tr["frame"] == frame, "particle"]) - set(fits.index)
    shape = tuple(stored["stack_shape"][1:])
    demo = S.demo_window(tr, fits["D_um2_per_s"].to_dict(), mpp, history, shape, S.DEMO_WINDOW_UM, S.DEMO_N,
                         S.DEMO_STEP_UM)
    if (demo["frame"], demo["particles"], demo["x0_um"], demo["y0_um"]) != (
            stored["demo"]["frame"], stored["demo"]["particles"], stored["demo"]["x0_um"], stored["demo"]["y0_um"]):
        raise ValueError(f"{film}: demonstration {stored['demo']} in the raw import, {demo} recomputed")
    background = TP.average_frames(np.asarray(stored["frames"]), stored["frame_indices"].index(demo["frame"]))
    return {"film": film, "medium": medium, "size": size, "fps": fps, "mpp": mpp, "frame": frame, "history": history,
            "tracks": fitted, "present": present, "n_present": n_present, "d_map": fits["D_um2_per_s"].to_dict(),
            "n_fitted": len(fits), "unfitted_present": unfitted_present, "background": background,
            "shape": shape, "tif_path": stored["tif_path"], "demo": demo}


def drawn_points(p: dict, ids, figure: str, frame: int) -> pd.DataFrame:
    """The points render_tracks_on_ax draws: tracks present in the frame, inside the history window."""
    t = p["tracks"][p["tracks"]["particle"].isin(ids)]
    t = t[(t["frame"] >= frame - p["history"]) & (t["frame"] <= frame)].sort_values(["particle", "frame"])
    d = t["particle"].map(p["d_map"]).astype(float)
    return pd.DataFrame({"figure": figure, "medium": p["medium"], "film": p["film"], "frame_shown": frame,
                         "particle": t["particle"].to_numpy(), "frame": t["frame"].to_numpy(),
                         "x_px": t["x"].to_numpy(), "y_px": t["y"].to_numpy(), "x_um": t["x"].to_numpy() * p["mpp"],
                         "y_um": t["y"].to_numpy() * p["mpp"], "D_um2_s_n": d.to_numpy(),
                         "colour_value": (np.log10(1 + d.clip(0, TP.D_MAX)) / np.log10(1 + TP.D_MAX)).to_numpy()})


def draw(panels: dict, data: dict, path, background: bool) -> None:
    W = C.WIDTH_IN["full"]
    with C.style():
        fig, axes = plt.subplots(2, 2, figsize=(W, HEIGHT_DEMO_IN if background else HEIGHT_IN), layout="constrained")
        for i, size in enumerate(S.HYDROGEL_SIZES):
            for j, medium in enumerate(S.MEDIA):
                ax, p = axes[i, j], panels[(size, medium)]
                h, w = p["shape"]
                ids = p["demo"]["particles"] if background else sorted(p["present"])
                frame = p["demo"]["frame"] if background else p["frame"]
                tracks = p["tracks"][p["tracks"]["particle"].isin(ids)]
                if background:
                    dm = p["demo"]
                    x0, y0 = dm["x0_um"] / p["mpp"], dm["y0_um"] / p["mpp"]
                    x1, y1 = x0 + S.DEMO_WINDOW_UM[0] / p["mpp"], y0 + S.DEMO_WINDOW_UM[1] / p["mpp"]
                    xlim, ylim = (x0, x1), (y1, y0)
                    TP.render_frame_on_ax(ax, p["background"], cutout_bounds=(x0, x1, y0, y1), mpp=p["mpp"],
                                          scalebar_thickness=SCALEBAR_THICKNESS_PX, scalebar_fontsize=SCALEBAR_FONT_PT)
                else:
                    ax.set_facecolor("white")
                    ax.set_xlim(-0.5, w - 0.5)
                    ax.set_ylim(h - 0.5, -0.5)
                    ax.set_aspect("equal")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.minorticks_off()
                    TP.add_scalebar(ax, p["shape"], length_um=TP.SCALEBAR_UM, mpp=p["mpp"],
                                    thickness_px=SCALEBAR_THICKNESS_PX, font_size_pt=SCALEBAR_FONT_PT)
                    xlim, ylim = (-0.5, w - 0.5), (h - 0.5, -0.5)
                TP.render_tracks_on_ax(ax, tracks, p["fps"], p["mpp"], frame, color_mode="velocity",
                                       linewidth=LINEWIDTH, d_map=p["d_map"])
                TP.highlight_current_particles(ax, tracks, frame)
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.set_title(f"{S.MEDIUM_LABEL[medium]}, {S.size_label(data, size)}")
                ax.text(0.02, 0.97, "ABCD"[2 * i + j], transform=ax.transAxes, fontsize=10, fontweight="bold",
                        ha="left", va="top", color="white" if background else "black", zorder=10)
        sm = plt.cm.ScalarMappable(cmap="jet", norm=mcolors.LogNorm(vmin=1, vmax=1 + TP.D_MAX))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.8)
        cb.set_ticks([1 + v for v in CBAR_TICKS])
        cb.set_ticklabels([f"{v:g}" for v in CBAR_TICKS])
        cb.ax.minorticks_off()
        cb.set_label(r"$D$ per track (µm$^2$ s$^{-n}$)")
        (C.save_image if background else C.save_plot)(fig, path)
        plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    test_demo_window_synthetic()
    data = C.load_pkl("spt")
    out = C.folder("spt_traj")
    panels = {(s, m): panel_data(data, s, m) for s in S.HYDROGEL_SIZES for m in S.MEDIA}
    draw(panels, data, out / STEM, background=False)
    draw(panels, data, out / f"{STEM}_demo_bild", background=True)

    points, rows, excl = [], [], []
    for (size, medium), p in panels.items():
        label = data["dls"]["labels"][size]
        dm = p["demo"]
        points += [drawn_points(p, sorted(p["present"]), "comparison", p["frame"]),
                   drawn_points(p, dm["particles"], "demonstration", dm["frame"])]
        C.write_csv(pd.DataFrame(p["background"]).rename(columns=lambda c: f"col_{c}"),
                    out / f"{STEM}_plotdaten_bild_{medium}_{label}nm")
        d_present = np.array([p["d_map"][k] for k in p["present"]])
        rows.append({"medium": medium, "size_dls_nm": label, "film": p["film"], "fps": p["fps"], "mpp_um": p["mpp"],
                     "frame": p["frame"], "history_frames": p["history"], "fitted_tracks_film": p["n_fitted"],
                     "tracks_drawn_comparison": len(p["present"]), "demo_frame": dm["frame"],
                     "demo_window_x0_um": dm["x0_um"], "demo_window_y0_um": dm["y0_um"],
                     "tracks_drawn_demo": len(dm["particles"]),
                     "demo_particles": " ".join(str(k) for k in dm["particles"]),
                     "demo_D": " ".join(f"{p['d_map'][k]:.3g}" for k in dm["particles"]),
                     "film_median_D": float(10 ** dm["log10_median_D"]),
                     "median_D_drawn": float(np.median(d_present)), "D_above_D_MAX": int((d_present > TP.D_MAX).sum()),
                     "unfitted_tracks_in_frame": len(p["unfitted_present"]), "frame_px": f"{p['shape'][1]} x {p['shape'][0]}"})
        excl.append(dict(file=p["film"], step="selection c: tracks present in the frame (E074)", parameter="frame",
                         n_before=p["n_fitted"], n_after=len(p["present"]),
                         reason=f"frame {p['frame']} (most fitted tracks present); the other fitted tracks of the film "
                                "are not drawn"))
        if p["unfitted_present"]:
            excl.append(dict(file=p["film"], step="colour by per-track D", parameter="per-track fit",
                             n_before=len(p["present"]) + len(p["unfitted_present"]), n_after=len(p["present"]),
                             reason="tracks in the frame without a per-track fit (no D) are not drawn"))
        excl.append(dict(file=p["film"], step="demonstration: 5 tracks in 30 x 20 µm (user 2026-12-10, E075 B)",
                         parameter=f"DEMO_N = {S.DEMO_N}, DEMO_WINDOW_UM = {S.DEMO_WINDOW_UM}", n_before=p["n_fitted"],
                         n_after=len(dm["particles"]),
                         reason=f"frame {dm['frame']}: the 5 tracks inside the window with D nearest the film median"))
    table = pd.DataFrame(rows)
    C.write_csv(pd.concat(points, ignore_index=True), out / f"{STEM}_plotdaten_tracks")
    C.write_data(table, out / f"{STEM}_daten", "SPT figure 1: films, frames and tracks drawn",
                 notes=("E074 (user 2026-12-09): comparison without film background, frame with the most fitted "
                        "tracks; demonstration: 5 tracks in a 30 x 20 µm excerpt on the film frame (user 2026-12-10, "
                        "E075 B: D near the film median); history 0.5 s; colour = per-track "
                        f"D of the fit MSD, jet over log10(1 + D) / log10(1 + {TP.D_MAX:g}).",))
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "SPT figure 1: tracks not drawn")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "decision": "E074 (user, 2026-12-09)",
                           "renderer": "hydro_analysis/Trajectory/trajectory_plotter.py (render_tracks_on_ax, "
                                       "highlight_current_particles, render_frame_on_ax, add_scalebar)",
                           "history_s": TP.TRACK_HISTORY_SECONDS, "D_MAX": TP.D_MAX, "linewidth": LINEWIDTH,
                           "demo_rule": "_spt.demo_window: 30 x 20 µm, 5 tracks with past track inside, D nearest the "
                                        "film median (user 2026-12-10, E075 B)",
                           "panels": table.to_dict("records"),
                           "tif_paths": {f"{k[1]} {k[0]:g}": p["tif_path"] for k, p in panels.items()}})
    print(table[["medium", "size_dls_nm", "film", "frame", "tracks_drawn_comparison", "demo_frame", "demo_window_x0_um",
                 "demo_window_y0_um", "demo_particles", "demo_D", "film_median_D"]].to_string(index=False))


if __name__ == "__main__":
    main()
