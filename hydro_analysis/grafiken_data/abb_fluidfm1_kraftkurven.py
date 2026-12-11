"""
Grafiken_Data, FluidFM figure (user, 2026-12-07/08): force curves of BSA-modified, PEG-modified and bare colloidal
probes on the hydrogel. Shows that the retract curves have no adhesion (no negative force beyond the noise). Only the
curves are shown: no adhesion force, work or other key figure is extracted (user, 2026-12-08, E065 D).

Consumer stage: reads only 00_Daten_pkl/fluidfm_daten.pkl (daten_pickeln.py; raw Igor exports of
E:\\Daten Promotion Sicherung\\FluidFM read with afm_force_distance_curve.load_segments). One exported curve per coating
on the hydrogel. Every raw point is drawn (rasterized dots); no baseline correction, no binning or averaging, no contact
shift. The exported curves already have their non-contact baseline at 0 (mean of separation < -400 nm within
+-0.004 nN in all six files), so F = 0 is drawn as it is exported.
x axis: indentation delta exported by the AFM software (SepCPH columns), delta = 0 its contact point.
Top row: whole force range. Bottom row: the same points with the force axis limited to ZOOM_YLIM_NN around F = 0, so
that a negative force of the retract curve would be visible; points above the limit are only in the top row.
The glass controls are in the pickle and not shown here.
Writes to 06_Partikel_Gel_Wechselwirkung: abb_fluidfm1_kraftkurven.pdf (full width), abb_fluidfm1_kraftkurven.json
(files, number of points, axis limits), abb_fluidfm1_kraftkurven_plotdaten.csv (every plotted point: coating, segment,
separation, force; user 2026-12-09) and abb_fluidfm1_kraftkurven_exclusions.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from hydro_analysis.AFM_Agnes.afm_force_distance_curve import RAW_ALPHA, RAW_SIZE, SEGMENTS, ZERO_COLOR
from hydro_analysis.grafiken_data import _common as C

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_fluidfm1_kraftkurven"
ORDER = ("bsa", "peg", "bare")          # order of the user's request (BSA, PEG, uncoated)
TITLES = {"bsa": "BSA-modified", "peg": "PEG-modified", "bare": "Uncoated"}
SURFACE = "hydrogel"
ZOOM_YLIM_NN = (-0.4, 0.6)              # set by Claude: contains every point below 0 of the three hydrogel curves
HEIGHT_IN = 4.20                        # set by Claude: two rows in full width (style guide: shared axes)
RAW_SIZE_PT = 2 * RAW_SIZE              # marker size of the raw dots (afm_force_distance_curve: 0.8)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("fluidfm")
    out = C.folder("interaction")
    info, plotted = {}, []
    with C.style():
        fig, axes = plt.subplots(2, 3, figsize=(C.WIDTH_IN["full"], HEIGHT_IN), sharex="col", sharey="row",
                                 layout="constrained")
        for j, cat in enumerate(ORDER):
            curve = data["curves"][(cat, SURFACE)]
            info[cat] = {"file": curve["file"], "n_points": {s: len(df) for s, df in curve["segments"].items()}}
            for seg, df in curve["segments"].items():
                plotted.append(pd.DataFrame({"coating": cat, "surface": SURFACE, "segment": seg,
                                             "segment_label": SEGMENTS[seg][0], "sep_nm": df["sep_nm"].to_numpy(),
                                             "force_nN": df["force_nN"].to_numpy()}))
            for i, ax in enumerate(axes[:, j]):
                ax.axhline(0.0, color=ZERO_COLOR, lw=0.8, zorder=1)
                for seg, (label, base, dark) in SEGMENTS.items():
                    df = curve["segments"][seg]
                    ax.plot(df["sep_nm"], df["force_nN"], ".", ms=RAW_SIZE_PT, mew=0, color=base,
                            alpha=RAW_ALPHA if i == 0 else min(1.0, 2 * RAW_ALPHA), rasterized=True, zorder=2)
                ax.minorticks_on()
                ax.text(0.03, 0.95, "ABCDEF"[3 * i + j], transform=ax.transAxes, fontsize=10, fontweight="bold",
                        ha="left", va="top")
            axes[0, j].set_title(TITLES[cat])   # panel heading, 9 pt semibold
            axes[1, j].set_xlabel(r"Indentation $\delta$ (nm)")
        for ax in axes[1]:
            ax.set_ylim(*ZOOM_YLIM_NN)
        axes[0, 0].set_ylabel(r"Force $F$ (nN)")
        axes[1, 0].set_ylabel(r"Force $F$ (nN), near 0")
        axes[0, 0].legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color=base, label=label)
                                   for label, base, _ in SEGMENTS.values()], loc="center left")
        C.save_plot(fig, out / STEM)
        ylim_top = axes[0, 0].get_ylim()
        plt.close(fig)

    C.write_csv(pd.concat(plotted, ignore_index=True), out / f"{STEM}_plotdaten")
    used = {Path(v["file"]).name for v in info.values()}
    excl = [dict(file=v["file"], step="curves shown", parameter="SURFACE", n_before=1, n_after=0,
                 reason=f"{k[0]} on {k[1]}: glass control, not part of this figure")
            for k, v in data["curves"].items() if Path(v["file"]).name not in used]
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "FluidFM figure: curves of the pickle not shown")
    C.sidecar(out / STEM, {"source": str(C.PKL["fluidfm"]), "surface": SURFACE, "curves": info,
                           "processing": "none: raw exported points, no baseline correction, binning or contact shift",
                           "ylim_top_nN": list(ylim_top), "ylim_zoom_nN": list(ZOOM_YLIM_NN),
                           "key_figures": "none (user, 2026-12-08, E065 D)"})
    print(f"FluidFM figure: {len(info)} hydrogel curves shown ("
          + ", ".join(f"{k}: " + "/".join(str(n) for n in v['n_points'].values()) for k, v in info.items())
          + f" points approach/retract); {len(excl)} glass controls not shown")


if __name__ == "__main__":
    main()
