"""
Grafiken_Data, SPT figure 6 (user, 2026-12-09): D and n without and with correction for the localisation error, buffer
and hydrogel (20 mg/mL), 35 and 50 nm (DLS labels), as boxplots; with the hydrogel MSD of 50 nm with and without the
offset subtracted.

Names (user, 2026-12-09): "MSD" = fit 4 D tau^n over 6 lags (V1, main result, E047/E068); "MSD + loc. error" = fit
4 D tau^n + 4 sigma^2 (V3), sigma = mean localisation error of the immobilised particles at the pixel size of the size
(E042 B; appendix, E068). Buffer V3: MSD_FromTrackmate_D0_V3_locerror_immob.py (E072 A, user 2026-12-09).

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt).
A, B: per-film values of D and n (one value per film, unweighted box, whiskers 1.5 IQR, every film also drawn as a point
at the exact x position, no jitter); per size buffer and hydrogel, each with "MSD" (filled box) and "MSD + loc. error"
(open box). Buffer in the base colour of the size, hydrogel in the dark colour, cross-hatched (style guide section 11).
C: the film MSD_FILM (user selection for the dissertation, MSD_per_file_20mg.DISSERTATION_FILES), cached eMSD and
eMSD - 4 sigma^2 with the sigma of that film in the V3 fit, lag time 0 to TAU_MAX_S on linear axes (user, 2026-12-09:
"nur t von 0 - 0.2 anzeigen"; linear MSD axis set by Claude); fit curve "MSD" on the eMSD and the power-law part
4 D tau^n of "MSD + loc. error" on the offset-subtracted eMSD, both over the 6 fit lags; dotted line 4 sigma^2. Lags
beyond TAU_MAX_S are not drawn and counted in the JSON.
Writes to 14_SPT_Lokalisierungsfehler: abb_spt6_lokalisierungsfehler.pdf (full width), _daten.csv (box
statistics), _plotdaten_filme.csv (the per-film values of A and B), _plotdaten_msd.csv (points and curves of C), .json,
_exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, LogLocator, MultipleLocator

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt6_lokalisierungsfehler"
MSD_FILM = "50 nm B2_1d_01_processed_Tracks.xml"   # user selection for the dissertation (Abb24, 2026-10-14)
FIT_LAGS = 6                                       # E004 A
TAU_MAX_S = 0.2                                    # user, 2026-12-09
HEIGHT_IN = 4.6                                    # set by Claude: two box panels above, MSD panel below, full width
BOX_ALPHA = 0.8
MEDIUM_TICK = {"buffer": "Buffer", "hydrogel": "Hydrogel"}


def box_panel(ax, f: pd.DataFrame, data: dict, column: str, ylabel: str, log: bool) -> list:
    pos, rows, allv, ticks, labels = 0.0, [], [], [], []
    for size in S.HYDROGEL_SIZES:
        start = pos
        for medium in S.MEDIA:
            sub = f[(f["size_nominal_nm"] == size) & (f["medium"] == medium)]
            face, line = S.colors(medium, size)
            for fit in ("v1", "v3"):
                v = sub[f"n_{fit}" if column == "n" else f"D_{fit}_um2_s"].to_numpy(float)
                bp = ax.boxplot([v], positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                                medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=0.8, color=line),
                                capprops=dict(lw=0.8, color=line))
                box = bp["boxes"][0]
                box.set_facecolor(face if fit == "v1" else "white")
                box.set_alpha(BOX_ALPHA)
                box.set_edgecolor(line)
                box.set_linewidth(0.8)
                if medium == "hydrogel" and fit == "v1":
                    S.hatch_patch(box, line)
                ax.plot(np.full(len(v), pos), v, "o", ms=2.5, mfc=face if fit == "v1" else "white", mec=line, mew=0.6,
                        alpha=0.7, ls="none", zorder=3)
                allv.append(v)
                rows.append({"size_dls_nm": data["dls"]["labels"][size], "medium": medium, "fit": S.METHOD_LABEL[fit],
                             "quantity": column, "N_films": len(v), "median": float(np.median(v)),
                             "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75)),
                             "min": float(v.min()), "max": float(v.max())})
                pos += 1
            ticks.append(pos - 1.5)
            labels.append(MEDIUM_TICK[medium])
            pos += 0.4
        ax.text((start + pos - 1.4) / 2, 0.98, S.size_label(data, size), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8)
        if size != S.HYDROGEL_SIZES[-1]:
            ax.axvline(pos - 0.2, color="0.6", lw=0.6, zorder=0)
        pos += 0.6
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_xlim(-0.6, pos - 1.4)
    allv = np.concatenate(allv)
    lo, hi = allv.min(), allv.max()
    if log:
        ax.set_yscale("log")
        S.add_log_minor_ticks(ax)
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(lo / 1.3, hi * 2.5)
    else:
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.2 * (hi - lo))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylabel(ylabel)
    return rows


def msd_panel(ax, data: dict) -> tuple[pd.DataFrame, dict]:
    f = data["files"]
    row = f[(f["medium"] == "hydrogel") & (f["file"] == MSD_FILM)]
    if len(row) != 1:
        raise ValueError(f"{MSD_FILM} not in spt_daten.pkl")
    row = row.iloc[0]
    e = data["curves"][("hydrogel", MSD_FILM)]["emsd"]
    lag, ev = e.index.to_numpy(float), e.to_numpy(float)
    sigma_um = row["sigma_v3_nm"] / 1000.0
    corr = ev - 4 * sigma_um ** 2
    shown = lag <= TAU_MAX_S
    face, line = S.colors("hydrogel", row["size_nominal_nm"])
    ax.plot(lag[shown], ev[shown], "o", ms=3.5, mfc=face, mec=line, mew=0.6, ls="none", zorder=3)
    ax.plot(lag[shown], corr[shown], "o", ms=3.5, mfc="white", mec=line, mew=0.6, ls="none", zorder=3)
    t = np.linspace(lag[0], lag[FIT_LAGS - 1], 50)
    y1 = 4 * row["D_v1_um2_s"] * t ** row["n_v1"]
    y3 = 4 * row["D_v3_um2_s"] * t ** row["n_v3"]
    ax.plot(t, y1, color="black", lw=1.5, zorder=4)
    ax.plot(t, y3, color="black", lw=1.5, ls=(0, (5, 1.5)), zorder=4)
    ax.axhline(4 * sigma_um ** 2, color="0.5", lw=0.8, ls=":", zorder=1)
    ax.axhline(0.0, color="0.8", lw=0.6, zorder=0)
    ax.set_xlim(0, TAU_MAX_S)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_minor_locator(MultipleLocator(0.025))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ymax = max(ev[shown].max(), y1.max())
    ax.set_ylim(min(0.0, corr[shown].min() * 1.1), ymax * 1.08)
    ax.set_xlabel(r"Lag time $\tau$ (s)")
    ax.set_ylabel(r"MSD (µm$^2$)")
    ax.set_title(f"{S.MEDIUM_LABEL['hydrogel']}, {S.size_label(data, row['size_nominal_nm'])}, film "
                 f"{S.film_name(MSD_FILM)}")
    ax.legend(handles=[
        Line2D([], [], marker="o", ms=3.5, mfc=face, mec=line, mew=0.6, ls="none", label="eMSD"),
        Line2D([], [], marker="o", ms=3.5, mfc="white", mec=line, mew=0.6, ls="none", label=r"eMSD $-$ 4$\sigma^2$"),
        Line2D([], [], color="black", lw=1.5, label=rf"Fit MSD: $4D\tau^n$, $n$ = {row['n_v1']:.2f}"),
        Line2D([], [], color="black", lw=1.5, ls=(0, (5, 1.5)),
               label=rf"Fit MSD + loc. error: $4D\tau^n$ part, $n$ = {row['n_v3']:.2f}"),
        Line2D([], [], color="0.5", lw=0.8, ls=":", label=rf"$4\sigma^2$, $\sigma$ = {row['sigma_v3_nm']:.0f} nm"),
    ], loc="upper left")
    table = pd.concat([
        pd.DataFrame({"kind": "eMSD", "lag_s": lag, "msd_um2": ev, "shown": shown}),
        pd.DataFrame({"kind": "eMSD - 4 sigma^2", "lag_s": lag, "msd_um2": corr, "shown": shown}),
        pd.DataFrame({"kind": "fit MSD 4 D tau^n", "lag_s": t, "msd_um2": y1, "shown": True}),
        pd.DataFrame({"kind": "fit MSD + loc. error, 4 D tau^n part", "lag_s": t, "msd_um2": y3, "shown": True}),
    ], ignore_index=True)
    return table, {"film": MSD_FILM, "sigma_nm": float(row["sigma_v3_nm"]), "tau_max_s": TAU_MAX_S,
                   "lags_shown": int(shown.sum()), "lags_not_shown_beyond_tau_max": int((~shown).sum()),
                   "points_le_0_after_subtraction_shown": int((corr[shown] <= 0).sum()),
                   "D_msd": float(row["D_v1_um2_s"]), "n_msd": float(row["n_v1"]),
                   "D_msd_locerr": float(row["D_v3_um2_s"]), "n_msd_locerr": float(row["n_v3"])}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("spt")
    out = C.folder("spt_locerr")
    f = data["files"][data["files"]["size_nominal_nm"].isin(S.HYDROGEL_SIZES)]
    with C.style():
        fig = plt.figure(figsize=(C.WIDTH_IN["full"], HEIGHT_IN), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=(1.15, 1.0))
        ax_d, ax_n, ax_m = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        rows = box_panel(ax_d, f, data, "D", r"Diffusion coefficient $D$ (µm$^2$ s$^{-n}$)", True)
        rows += box_panel(ax_n, f, data, "n", r"Anomalous exponent $n$", False)
        fig.legend(handles=[Patch(facecolor="0.55", edgecolor="0.3", lw=0.8, label=f"Fit {S.METHOD_LABEL['v1']} (filled)"),
                            Patch(facecolor="white", edgecolor="0.3", lw=0.8,
                                  label=f"Fit {S.METHOD_LABEL['v3']} (open)")],
                   loc="outside upper center", ncols=2)
        msd, info = msd_panel(ax_m, data)
        for ax, letter in zip((ax_d, ax_n, ax_m), "ABC"):
            ax.text(-0.02, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
        C.save_plot(fig, out / STEM)
        plt.close(fig)
    stats = pd.DataFrame(rows)
    C.write_data(stats, out / f"{STEM}_daten", "SPT figure 6: per-film D and n, MSD and MSD + loc. error",
                 notes=("MSD = 4 D tau^n (V1), MSD + loc. error = 4 D tau^n + 4 sigma^2 (V3), both over 6 lags; "
                        "one value per film, boxes unweighted. D in µm² s^-n.",))
    films = f[["medium", "size_nominal_nm", "label_dls_nm", "file", "num_tracks_fit", "D_v1_um2_s", "D_v1_err", "n_v1",
               "n_v1_err", "D_v3_um2_s", "D_v3_err", "n_v3", "n_v3_err", "sigma_v3_nm"]].rename(columns=lambda c: c
               .replace("_v1", "_msd").replace("_v3", "_msd_locerr"))
    C.write_csv(films, out / f"{STEM}_plotdaten_filme")
    C.write_csv(msd, out / f"{STEM}_plotdaten_msd")
    other = data["files"][~data["files"]["size_nominal_nm"].isin(S.HYDROGEL_SIZES)]
    C.write_exclusions([dict(file=r.file, step="sizes shown", parameter="HYDROGEL_SIZES", n_before=1, n_after=0,
                             reason=f"{r.medium} {r.label_dls_nm} nm: only the sizes measured in the hydrogel are shown")
                        for r in other.itertuples()], out / f"{STEM}_exclusions", "SPT figure 6: films not shown")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "names": S.METHOD_LABEL, "msd_panel": info,
                           "decision": "E072 A (buffer V3 run, user 2026-12-09)", "statistics": stats.to_dict("records")})
    print(stats.pivot_table(index=["size_dls_nm", "medium", "quantity"], columns="fit", values="median").to_string())
    print(info)


if __name__ == "__main__":
    main()
