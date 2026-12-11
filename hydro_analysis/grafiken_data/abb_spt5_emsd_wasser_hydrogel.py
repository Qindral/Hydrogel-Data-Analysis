"""
Grafiken_Data, SPT figure 5 (user, 2026-12-09): ensemble MSD of buffer and hydrogel (20 mg/mL) for 35 and 50 nm
(DLS labels) in one plot, with the fit MSD = 4 D tau^n ("MSD", user 2026-12-09).

E071 D (user, 2026-12-09): per condition (medium and size) one selected film with its own fit. E076 B (user,
2026-12-10): the films of the trajectory figure, _spt.TRAJECTORY_FILMS (35 nm water_4 and 20nm_1d_B3_04, 50 nm
water_04 and B2_1d_01). The other films are listed in the exclusion log as "not shown".

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt): the cached eMSD of the film (every lag of
the cache, values <= 0 not drawable on the log axes and counted) and the cached per-file fit of the pipeline
(run_spt_uncorrected_powerlaw.py, 4 D tau^n over the first 6 lags, E004 A, E047, E068); nothing is refitted here.
The fit curve is drawn over the fitted lags (lag 1 to 6 of the film).
Colours: size colour, buffer base, hydrogel dark (style guide section 11); markers of the eMSD in the face colour with
the line colour as edge, hydrogel markers filled dark, buffer markers base; fit curve 1.5 pt in the dark colour,
buffer dashed.
Writes to 13_SPT_Ensemble_MSD: abb_spt5_emsd_wasser_hydrogel.pdf (narrow), abb_spt5_emsd_wasser_hydrogel_fits.csv
(film, D, n with errors), abb_spt5_emsd_wasser_hydrogel_plotdaten.csv (eMSD points and fit curves),
abb_spt5_emsd_wasser_hydrogel.json, abb_spt5_emsd_wasser_hydrogel_exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt5_emsd_wasser_hydrogel"
FILM_RULE = "films of the trajectory figure (_spt.TRAJECTORY_FILMS)"   # E076 B, user 2026-12-10
MARKERS = {"buffer": "o", "hydrogel": "s"}
BUFFER_DASH = (0, (5, 1.5))
N_CURVE = 50


def select_film(data: dict, medium: str, size: float) -> tuple[pd.Series, list]:
    films = S.films(data, medium, size)
    sel = films[films["file"] == S.TRAJECTORY_FILMS[(size, medium)]]
    if len(sel) != 1:
        raise ValueError(f"{S.TRAJECTORY_FILMS[(size, medium)]} not in spt_daten.pkl ({medium} {size:g} nm)")
    best = sel.iloc[0]
    excl = [dict(file=r.file, step="film shown (E071 D, E076 B)", parameter="FILM_RULE", n_before=1, n_after=0,
                 reason=f"{medium} {S.size_label(data, size)}: one film per condition, shown {S.film_name(best['file'])} "
                        f"({best['num_tracks_fit']} tracks); this film {r.num_tracks_fit} tracks")
            for r in films[films["file"] != best["file"]].itertuples()]
    return best, excl


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("spt")
    out = C.folder("spt_emsd")
    fits, excl, pdata, handles = [], [], [], []
    w = C.WIDTH_IN["narrow"]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        for size in S.HYDROGEL_SIZES:
            for medium in S.MEDIA:
                film, e = select_film(data, medium, size)
                excl += e
                face, line = S.colors(medium, size)
                curve = data["curves"][(medium, film["file"])]
                emsd, n_fit = curve["emsd"], int(curve["fit_points"])
                lag, msd = emsd.index.to_numpy(float), emsd.to_numpy(float)
                ok = msd > 0
                ax.plot(lag[ok], msd[ok], MARKERS[medium], ms=3, mfc=face, mec=line, mew=0.6, ls="none", zorder=3)
                t = np.linspace(lag[0], lag[n_fit - 1], N_CURVE)
                y = 4 * film["D_v1_um2_s"] * t ** film["n_v1"]
                ls = "-" if medium == "hydrogel" else BUFFER_DASH
                ax.plot(t, y, color=line, lw=1.5, ls=ls, zorder=4)
                label = f"{S.MEDIUM_LABEL[medium]}, {S.size_label(data, size)}"
                handles.append(Line2D([], [], marker=MARKERS[medium], ms=3, mfc=face, mec=line, mew=0.6, color=line,
                                      lw=1.5, ls=ls, label=f"{label}: $D$ = {film['D_v1_um2_s']:.2f}, "
                                                           f"$n$ = {film['n_v1']:.2f}"))
                fits.append({"medium": medium, "size_dls_nm": data["dls"]["labels"][size], "film": film["file"],
                             "num_tracks_fit": int(film["num_tracks_fit"]), "fps": film["fps"],
                             "fit_lags": n_fit, "fit_lag_max_s": float(lag[n_fit - 1]),
                             "D_um2_s_n": film["D_v1_um2_s"], "D_err": film["D_v1_err"], "n": film["n_v1"],
                             "n_err": film["n_v1_err"], "model": film["model_v1"], "emsd_lags": len(lag),
                             "emsd_values_le_0": int((~ok).sum())})
                pdata.append(pd.DataFrame({"medium": medium, "size_dls_nm": data["dls"]["labels"][size],
                                           "film": film["file"], "kind": "eMSD", "lag_s": lag, "msd_um2": msd}))
                pdata.append(pd.DataFrame({"medium": medium, "size_dls_nm": data["dls"]["labels"][size],
                                           "film": film["file"], "kind": "fit 4 D tau^n", "lag_s": t, "msd_um2": y}))
        ax.set_xscale("log")
        ax.set_yscale("log")
        S.add_log_minor_ticks(ax)
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(r"Lag time $\tau$ (s)")
        ax.set_ylabel(r"MSD (µm$^2$)")
        handles.append(Line2D([], [], color="0.3", lw=1.5, label=r"Fit MSD = $4D\tau^n$ (first 6 lags)"))
        ax.legend(handles=handles, loc="upper left", fontsize=7)
        C.save_plot(fig, out / STEM)
        plt.close(fig)
    table = pd.DataFrame(fits)
    C.write_data(table, out / f"{STEM}_fits", "SPT figure 5: films shown and their fits (MSD = 4 D tau^n)",
                 notes=(f"E071 D, E076 B: one film per condition, {FILM_RULE}. "
                        "D and n: cached per-file fit of the pipeline over the first 6 lags, unchanged.",))
    C.write_csv(pd.concat(pdata, ignore_index=True), out / f"{STEM}_plotdaten")
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "SPT figure 5: films not shown")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "decision": "E071 D (user, 2026-12-09), E076 B (user, 2026-12-10)",
                           "film_rule": FILM_RULE, "fits": table.to_dict("records")})
    print(table[["medium", "size_dls_nm", "film", "num_tracks_fit", "D_um2_s_n", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
