"""
Grafiken_Data, FRAP figure 1 (user, 2026-12-07): image series of one FRAP measurement in the hydrogel (before
bleaching, directly after, recovery) with its intensity profile. Shows what a measurement looks like and that the
recovery takes place in the gel.

Consumer stage: reads only 00_Daten_pkl/frap_daten.pkl (daten_pickeln.py, run that first); nothing is fitted.
Measurement: gel_B1_1, the QC-passed gel measurement with the largest bleach depth K0 (E029 A, user 2026-10-22).
  A  last pre-bleach frame, B  first post-bleach frame (t = 0, definition of frap_analysis_v2.py),
  C  recovery: the post-bleach frame closest to RECOVERY_TIME_S (user, 2026-12-08: about 20 s after bleaching),
     raw 8-bit green-channel counts, full square frames (user, 2026-12-08), one linear grey scale for the three
     panels (percentiles of the pre-bleach frame, as frap_recovery_image_panels.py), 20 µm scale bar.
  D  radial intensity profile I_post(r) / I_pre(r) at PROFILE_TIMES_S (user, 2026-12-08: five time points of the
     recovery, centred, the whole Gaussian instead of one half; the frames of B and C are among them): azimuthal mean
     in 0.6 µm rings around the bleach centre, exactly as cached by frap_analysis_v2.profile_analysis
     (profile_frames[k]["ratio"]). The azimuthal mean averages all directions around the centre, left and right
     included (user, 2026-12-08: radial average of the right and the left side against noise); it is drawn at +r and
     mirrored at -r, so the two halves of each curve are the same values.
     I_pre is the mean of all pre-bleach frames, so the pre-bleach level is 1 by construction and drawn as a reference
     line. No correction for fading during acquisition is applied to the profile.
Writes to 05_FRAP: abb_frap1_bildserie.pdf (full width, images embedded unresampled), abb_frap1_bilder.png (panels A-C
alone, microscopy PNG 600 dpi), abb_frap1_profil_daten.csv (the profile values of D), abb_frap1_bildserie.json,
abb_frap1_bildserie_exclusions.csv, abb_frap1_plotdaten_<A|B|C>_*.csv (raw counts of the three frames shown). No other script reads these. The profile table holds each ring once (r >= 0).
"""
from __future__ import annotations

import sys

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from hydro_analysis.grafiken_data import _common as C

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_frap1_bildserie"
RECOVERY_TIME_S = 20.0                 # decided by user, 2026-12-08: recovery frame about 20 s after bleaching
CONTRAST_PERCENTILES = (0.5, 99.5)     # display only, as frap_recovery_image_panels.py
SCALEBAR_UM = 20.0                     # set by Claude
SCALEBAR_HEIGHT_FRACTION = 0.012       # style guide section 9: 1-1.5 % of the image height
PROFILE_TIMES_S = (0.0, 5.0, 10.0, 20.0, 60.0)   # PROPOSED, not approved: five times requested by user 2026-12-08;
                                                  # values set by Claude (0 s = panel B, 20 s = panel C); nearest frame
PROFILE_XLIM_UM = (-95.0, 95.0)        # +- profile_r_max_um of frap_analysis_v2 (whole cached profile, mirrored)
PROFILE_COLORS = ("#0f3d24", "#1a5e3c", "#237735", "#54ad49", "#a3d394")   # set by Claude: dark (t = 0) to light,
                                       # hydrogel green of abb_frap3 (style guide section 11, special marking C)
COLOR_PRE = "0.45"
PANEL_TITLES = {"pre": "Before bleaching", "post_first": "Directly after", "recovery": "Recovery"}

# Layout (inches; figure full width, 1.42:1; square image panels)
MARGIN_LEFT, MARGIN_RIGHT, GAP_X = 0.30, 0.62, 0.06
TOP_MARGIN = 0.30
CBAR_GAP, CBAR_WIDTH = 0.08, 0.10
PROFILE_LEFT, PROFILE_RIGHT, PROFILE_BOTTOM, PROFILE_GAP = 0.62, 0.12, 0.45, 0.42


def _scalebar(ax, shape, mpp_um):
    h, w = shape
    bar = SCALEBAR_UM / mpp_um
    bh = SCALEBAR_HEIGHT_FRACTION * h
    x0, y0 = w * 0.95 - bar, h * 0.93
    ax.add_patch(Rectangle((x0, y0), bar, bh, color="white", lw=0))
    ax.text(x0 + bar / 2, y0 - 0.02 * h, f"{SCALEBAR_UM:g} µm", color="white", fontsize=8, ha="center", va="bottom",
            path_effects=[pe.withStroke(linewidth=1.0, foreground="black")])


def _image_axes(fig, n):
    W, H = fig.get_size_inches()
    side_w = (W - MARGIN_LEFT - MARGIN_RIGHT - (n - 1) * GAP_X) / n
    side_h = side_w
    bottom = H - TOP_MARGIN - side_h
    axes = [fig.add_axes(((MARGIN_LEFT + i * (side_w + GAP_X)) / W, bottom / H, side_w / W, side_h / H))
            for i in range(n)]
    x_cb = MARGIN_LEFT + n * side_w + (n - 1) * GAP_X + CBAR_GAP
    cax = fig.add_axes((x_cb / W, bottom / H, CBAR_WIDTH / W, side_h / H))
    return axes, cax, bottom


def draw_images(fig, images, t_s, mpp_um, keys, norm):
    axes, cax, bottom = _image_axes(fig, len(keys))
    for i, (ax, key) in enumerate(zip(axes, keys)):
        img = images[key]
        if img.shape[0] != img.shape[1]:
            raise ValueError(f"frame {key} is not square: {img.shape}")
        ax.imshow(img, cmap="gray", norm=norm, interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.minorticks_off()
        ax.set_title(f"{PANEL_TITLES[key]}, $t$ = {t_s[key]:.1f} s", pad=3)   # style guide section 4: 9 pt semibold
        ax.text(0.03, 0.97, "ABC"[i], transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="top",
                color="white", path_effects=[pe.withStroke(linewidth=1.0, foreground="black")])   # inside the image
        if i == len(keys) - 1:
            _scalebar(ax, img.shape, mpp_um)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap="gray"), cax=cax, extend="both")
    cb.set_label("Intensity (counts)", fontsize=9)
    cb.ax.tick_params(labelsize=8, which="both", direction="in")
    cb.ax.minorticks_off()
    return bottom


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("frap")
    series = data["image_series"]
    mid = series["measurement_id"]
    curve = data["curves"][mid]
    keys = ["pre", "post_first", "recovery"]
    post_t = np.asarray(series["post_t_s"], float)
    idx_pre, idx_first = len(series["pre"]) - 1, 0
    idx_rec = int(np.argmin(np.abs(post_t - RECOVERY_TIME_S)))
    images = {"pre": series["pre"][idx_pre], "post_first": series["post"][idx_first], "recovery": series["post"][idx_rec]}
    t_img = {"pre": float(series["pre_t_s"][idx_pre]), "post_first": float(post_t[idx_first]),
             "recovery": float(post_t[idx_rec])}
    index = {"pre": idx_pre, "post_first": idx_first, "recovery": idx_rec}
    frames = curve["profile_frames"]
    idx_prof = [int(np.argmin(np.abs(post_t - ts))) for ts in PROFILE_TIMES_S]
    if len(set(idx_prof)) != len(idx_prof) or not {idx_first, idx_rec} <= set(idx_prof):
        raise ValueError(f"PROFILE_TIMES_S {PROFILE_TIMES_S} must give distinct frames including {idx_first} and {idx_rec}")
    for k in idx_prof:
        if frames[k]["frame"] != k or not np.isclose(frames[k]["t_s"], curve["t_s"][k]):
            raise ValueError(f"{mid}: cached profile frame {k} does not match the image frame")
    r = curve["profile_r_um"]
    profiles = {k: np.asarray(frames[k]["ratio"], float) for k in idx_prof}
    t_prof = {k: float(curve["t_s"][k]) for k in idx_prof}
    vmin, vmax = np.percentile(images["pre"], CONTRAST_PERCENTILES)
    norm = Normalize(vmin=vmin, vmax=vmax)

    out = C.folder("frap")
    W, H = C.WIDTH_IN["full"], C.WIDTH_IN["full"] / C.RATIO
    with C.style():
        fig = plt.figure(figsize=(W, H), layout="none")
        img_bottom = draw_images(fig, images, t_img, series["mpp_um"], keys, norm)
        top = img_bottom - PROFILE_GAP
        ax = fig.add_axes((PROFILE_LEFT / W, PROFILE_BOTTOM / H, (W - PROFILE_LEFT - PROFILE_RIGHT) / W,
                           (top - PROFILE_BOTTOM) / H))
        ax.axhline(1.0, color=COLOR_PRE, lw=1.0, ls=(0, (4, 3)), label="Before bleaching")
        for k, color in zip(idx_prof, PROFILE_COLORS):
            ax.plot(np.concatenate([-r[::-1], r]), np.concatenate([profiles[k][::-1], profiles[k]]), color=color,
                    lw=1.2, label=f"$t$ = {t_prof[k]:.1f} s")
        ax.set_xlim(*PROFILE_XLIM_UM)
        ax.set_xlabel(r"Radial position from bleach centre $r$ (µm)")
        ax.set_ylabel(r"Relative intensity $I/I_\mathrm{pre}$")
        ax.minorticks_on()
        ax.legend(loc="lower left")
        ax.text(-0.075, 1.02, "D", transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")
        C.save_plot(fig, out / STEM)
        plt.close(fig)

        # microscopy panels alone, PNG 600 dpi (style guide section 3)
        fig = plt.figure(figsize=(W, (C.WIDTH_IN["full"] - MARGIN_LEFT - MARGIN_RIGHT - 2 * GAP_X) / 3
                                  + TOP_MARGIN + 0.08), layout="none")
        draw_images(fig, images, t_img, series["mpp_um"], keys, norm)
        C.save_image(fig, out / "abb_frap1_bilder")
        plt.close(fig)

    for i, key in enumerate(keys):   # plot data of panels A-C (user, 2026-12-09): pixel counts, row = image row
        C.write_csv(pd.DataFrame(images[key]).rename(columns=lambda c: f"col_{c}"),
                    out / f"abb_frap1_plotdaten_{'ABC'[i]}_{key}_t_{t_img[key]:.1f}_s")
    table = pd.DataFrame({"r_um": r, **{f"ratio_t_{t_prof[k]:.1f}_s": profiles[k] for k in idx_prof}})
    t_list = ", ".join(f"{t_prof[k]:.3f}" for k in idx_prof)
    C.write_data(table, out / "abb_frap1_profil_daten", f"FRAP figure 1 D: radial profile I/I_pre of {mid}",
                 notes=(f"Ring width 0.6 µm around the bleach centre {series['profile_centre_px']} px (row, col); "
                        f"frames {idx_prof} at t = {t_list} s after the first post-bleach frame; drawn at +r and "
                        "mirrored at -r. I_pre = mean of all pre-bleach frames; no fading correction. "
                        "Source: frap_daten.pkl (frap_analysis_v2 profile_frames).",))
    others = data["measurements"]
    C.write_exclusions([dict(file=row.file, step="measurement shown", parameter="E029 A", n_before=1, n_after=0,
                             reason=f"{row.measurement_id}: one measurement is shown ({mid}, largest K0 of the "
                                    "QC-passed gel measurements)")
                        for row in others.itertuples() if row.measurement_id != mid],
                       out / f"{STEM}_exclusions", "FRAP figure 1: measurements not shown")
    C.sidecar(out / STEM, {
        "source": str(C.PKL["frap"]), "measurement": mid, "folder": series["folder"], "selection": series["selection"],
        "frames": {k: {"index": index[k], "t_s": t_img[k]} for k in keys},
        "recovery_frame_rule": f"post-bleach frame closest to {RECOVERY_TIME_S:g} s (user, 2026-12-08)",
        "frame_px": list(images["pre"].shape),
        "contrast": f"linear grey, percentiles {CONTRAST_PERCENTILES} of the pre-bleach frame, same in A-C",
        "contrast_vmin_vmax_counts": [float(vmin), float(vmax)], "mpp_um": series["mpp_um"],
        "scalebar_um": SCALEBAR_UM, "profile_centre_px": series["profile_centre_px"],
        "profile_frames": {int(k): t_prof[k] for k in idx_prof},
        "profile_times_rule": f"post-bleach frame closest to each of {PROFILE_TIMES_S} s (PROPOSED, not approved)",
        "profile_display": "azimuthal mean drawn at +r and mirrored at -r",
        "profile_min_ratio": {f"{t_prof[k]:.1f} s": float(np.nanmin(profiles[k])) for k in idx_prof},
        "image_processing": "none (raw green-channel counts, full frames)",
        "profile_reference": "I_pre = mean of all pre-bleach frames (frap_analysis_v2.profile_analysis)",
        "profile_far_field_mean_last_20_bins": {f"{t_prof[k]:.1f} s": float(np.nanmean(profiles[k][-20:]))
                                                 for k in idx_prof},
    })
    print(f"Figure 1: {mid}, frames pre {idx_pre}, post {idx_first} and {idx_rec} "
          f"(t = {curve['t_s'][idx_rec]:.1f} s); contrast {vmin:.1f}-{vmax:.1f} counts; profile minima "
          + ", ".join(f"{t_prof[k]:.1f} s: {np.nanmin(profiles[k]):.3f}" for k in idx_prof))


if __name__ == "__main__":
    main()
