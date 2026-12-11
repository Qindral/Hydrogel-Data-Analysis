"""
Grafiken_Data, FRAP figure 3 (user, 2026-12-08): recovery curves of 150 kDa FITC-dextran in buffer and in the hydrogel
(25 mg/mL), all curves together in one panel, linear time and intensity axes (no log axis).

Consumer stage: reads only 00_Daten_pkl/frap_daten.pkl (daten_pickeln.py). Curves are those of the FRAP value shown in
figure 2 (Kang et al. 2012, E063 B): F(t) in the drift-tracked nominal bleach ROI, fading-corrected with the v2
reference region and normalised to the pre-bleach level F_i = 1 (frap_kang_analysis.py, E061, E062 A), every
measurement one line, nothing averaged or smoothed. Before the bleach the last N_PRE pre-bleach frames of every
measurement are drawn at their real times (user, 2026-12-08: the last 3 pre-bleach frames for a uniform display; all
measurements have 7), as the normalised pre-bleach frames whose mean is F_i = 1 (kang2012 "F_pre" of the pickle); the
earlier pre-bleach frames are in the data table but not drawn. Pre-bleach and post-bleach segments are not joined across
the bleach. Colours (user, 2026-12-08): buffer blue, hydrogel green; the legend gives no number of measurements. Buffer = condition water, hydrogel = gel and
gel_interface pooled (user, 2026-10-14), as in abb_frap2_deff_d0.py. A measurement that fails qc_kang would be drawn
dashed (as frap_kang_figures.py); today all shown measurements pass.
Axis range as the existing recovery figure frap_depth_figures.py: t up to 150 s (user, 2026-10-07), left end -15 s so
that the pre-bleach frames show (from -12.4 s), F from 0 to 1.1 (user, 2026-10-08);
points beyond the range are counted per measurement in the JSON and in the data table, not removed from it.
Not shown: water_2 (no Kang curve, saturated pixels, E017 / user 2026-10-06) and the noFITC controls (not part of the
request "Wasser und Hydrogel"); both are listed in the exclusion log.
Writes to 05_FRAP: abb_frap3_recovery_kurven.pdf (narrow), abb_frap3_recovery_kurven_daten.csv (every point of
every shown measurement, pre- and post-bleach, with the columns drawn and inside_axes), abb_frap3_recovery_kurven.json, abb_frap3_recovery_kurven_exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

from hydro_analysis.grafiken_data import _common as C

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_frap3_recovery_kurven"
SAMPLE_TYPE = {"water": "Buffer", "gel": "Hydrogel", "gel_interface": "Hydrogel"}   # as abb_frap2_deff_d0.py
LABELS = {"Buffer": "Buffer", "Hydrogel": "Hydrogel 25 mg/mL"}
COLORS = {"Buffer": "#004cff", "Hydrogel": "#237735"}   # user, 2026-12-08: buffer blue, hydrogel green; style guide
                                                        # section 11: discrete series 2 base, special marking C base
N_PRE = 3                      # user, 2026-12-08: last 3 pre-bleach frames per measurement
XLIM_S = (-15.0, 150.0)        # right end user, 2026-10-07; left end as frap_depth_figures.RECOVERY_XLIM
YLIM = (0.0, 1.1)              # user, 2026-10-08
LINE_W, LINE_ALPHA = 1.0, 0.9  # style guide section 7: data line 1.0 with many series


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("frap")
    m = data["measurements"]
    excl, rows, info = [], [], {}
    for r in m.itertuples():
        if r.condition not in SAMPLE_TYPE:
            excl.append(dict(file=r.file, step="sample types shown", parameter="SAMPLE_TYPE", n_before=1, n_after=0,
                             reason=f"{r.measurement_id}: condition {r.condition}, not buffer or hydrogel"))
            continue
        k = data["curves"][r.measurement_id]["kang2012"]
        if k is None:
            excl.append(dict(file=r.file, step="Kang et al. 2012 curve", parameter="frap_kang_result.pkl", n_before=1,
                             n_after=0, reason=f"{r.measurement_id}: no Kang curve (left out upstream, E017)"))
            continue
        t_pre, f_pre = np.asarray(k["pre_t_s"], float), np.asarray(k["F_pre"], float)
        drawn_pre = np.arange(len(t_pre)) >= len(t_pre) - N_PRE
        t, f = np.asarray(k["t_s"], float), np.asarray(k["F"], float)
        beyond_x = int(((t < XLIM_S[0]) | (t > XLIM_S[1])).sum())
        in_x = (t >= XLIM_S[0]) & (t <= XLIM_S[1])
        beyond_y = int((in_x & ((f < YLIM[0]) | (f > YLIM[1]))).sum())
        stype = SAMPLE_TYPE[r.condition]
        info[r.measurement_id] = {"sample_type": stype, "condition": r.condition, "qc_kang": bool(r.kang2012_qc_kang),
                                  "n_points": len(t), "t_max_s": float(t.max()), "points_beyond_x": beyond_x,
                                  "points_beyond_y_within_x": beyond_y, "n_pre_frames": len(t_pre),
                                  "pre_t_drawn_s": t_pre[drawn_pre].tolist()}
        base = {"measurement_id": r.measurement_id, "sample_type": stype, "condition": r.condition,
                "qc_kang": bool(r.kang2012_qc_kang)}
        for phase, tt, ff, drawn in (("pre-bleach", t_pre, f_pre, drawn_pre), ("post-bleach", t, f, np.ones(len(t), bool))):
            inside = (tt >= XLIM_S[0]) & (tt <= XLIM_S[1]) & (ff >= YLIM[0]) & (ff <= YLIM[1])
            rows.append(pd.DataFrame({**base, "phase": phase, "t_s": tt, "F_over_Fi": ff, "drawn": drawn,
                                      "inside_axes": inside}))
    for mid in data["control_curves"]:
        excl.append(dict(file=data["control_curves"][mid]["folder"], step="sample types shown", parameter="SAMPLE_TYPE",
                         n_before=1, n_after=0, reason=f"{mid}: noFITC control, not buffer or hydrogel"))
    for e in data["control_exclusions"]:
        excl.append(dict(e, step=f"upstream: {e.get('step', '')}"))
    curves = pd.concat(rows, ignore_index=True)

    out = C.folder("frap")
    w = C.WIDTH_IN["narrow"]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        ax.axhline(1.0, color="0.65", lw=0.8, zorder=1)
        handles = []
        for stype in ("Buffer", "Hydrogel"):
            sub = curves[curves["sample_type"] == stype]
            for (mid, phase), g in sub[sub["drawn"]].groupby(["measurement_id", "phase"], sort=False):
                ax.plot(g["t_s"], g["F_over_Fi"], color=COLORS[stype], lw=LINE_W, alpha=LINE_ALPHA,
                        ls="-" if g["qc_kang"].iloc[0] else "--", zorder=3 if stype == "Buffer" else 2)
            handles.append(Line2D([], [], color=COLORS[stype], lw=LINE_W, label=LABELS[stype]))
        if not curves["qc_kang"].all():
            handles.append(Line2D([], [], color="0.4", lw=LINE_W, ls="--", label="Fails QC"))
        ax.set_xlim(*XLIM_S)
        ax.set_ylim(*YLIM)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_xlabel("Time $t$ (s)")
        ax.set_ylabel(r"Normalised fluorescence $F\,/\,F_\mathrm{i}$")
        ax.legend(handles=handles, loc="lower right")
        C.save_plot(fig, out / STEM)
        plt.close(fig)

    C.write_data(curves, out / f"{STEM}_daten", "FRAP recovery curves shown (Kang et al. 2012, F / F_i)",
                 notes=(f"Every pre- and post-bleach point of every shown measurement; drawn = False: pre-bleach frames "
                        f"before the last {N_PRE}; inside_axes = False: outside t {XLIM_S} s or F {YLIM}.",))
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "FRAP figure 3: measurements not shown")
    C.sidecar(out / STEM, {"source": str(C.PKL["frap"]), "curve": "Kang et al. 2012 F(t), fading-corrected, F_i = 1",
                           "pre_bleach": f"last {N_PRE} frames, F_pre = normalised pre-bleach frames (mean = F_i = 1)",
                           "axes": "linear", "xlim_s": XLIM_S, "ylim": YLIM, "measurements": info})
    for stype in ("Buffer", "Hydrogel"):
        ids = [k for k, v in info.items() if v["sample_type"] == stype]
        print(f"{stype}: {len(ids)} curves ({', '.join(ids)})")
    print("Points beyond 150 s: " + ", ".join(f"{k} {v['points_beyond_x']}/{v['n_points']}"
                                              for k, v in info.items() if v["points_beyond_x"]))
    print(f"Not shown: {len(excl)} rows in the exclusion log")


if __name__ == "__main__":
    main()
