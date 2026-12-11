"""
Grafiken_Data, SPT figure 2 (user, 2026-12-09): one iMSD plot (log-log) per measurement (film): every single-track
MSD, the ensemble MSD of the film and the expectation for free diffusion 4 D0_DLS tau. Buffer for all sizes, hydrogel
(20 mg/mL) for 35 and 50 nm. Shows how the single tracks lie around the expectation in buffer and in the gel.

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt). Per film the cached iMSD (one column per
track) and eMSD of the pipeline (run_spt_uncorrected_powerlaw.py, fit "MSD" = 4 D tau^n; tracks after the edge filter E001 A, the
10-frame filter and the drift subtraction E009 B), lag time in s; nothing is recomputed, averaged or fitted here.
Every lag of the cache is drawn; values <= 0 cannot be drawn on a log axis and are counted in the JSON. The axis
limits are the same for all films (XLIM_S, YLIM_UM2) so the films can be compared; points outside are counted.
D0_DLS = DLS diffusion coefficient of the size (core.io.get_dls_reference_maps, in the pickle).
Writes to 10_SPT_iMSD/je_Film one PDF per film (half width), imsd_<medium>_<label>nm_<film>.pdf, with its plot data
imsd_<...>_plotdaten.csv (user 2026-12-09: lag_s, one column per track, eMSD, 4 D0_DLS tau), and to 10_SPT_iMSD:
abb_spt2_imsd_uebersicht.csv (one row per film), abb_spt2_emsd_kurven.csv (eMSD of every film, long format,
long format), abb_spt2_imsd_je_film.json, abb_spt2_imsd_je_film_exclusions.csv.
"""
from __future__ import annotations

import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt2_imsd_je_film"
SIZES = {"buffer": (20.0, 50.0, 100.0, 200.0, 500.0, 1000.0), "hydrogel": S.HYDROGEL_SIZES}   # user, 2026-12-09
XLIM_S = (0.008, 12.0)          # set by Claude: covers the lags of all films (0.0105 to 10 s)
YLIM_UM2 = (1e-3, 1e3)          # set by Claude: same for all films
IMSD_COLOR, IMSD_ALPHA, IMSD_LW = "0.55", 0.25, 0.5   # set by Claude: single tracks thin grey, rasterized


def _safe(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", text).strip("_").lower()


def plot_film(data, row, path) -> dict:
    curve = data["curves"][(row.medium, row.file)]
    imsd, emsd = curve["imsd"], curve["emsd"]
    lag_i = imsd.index.to_numpy(float)
    vals = imsd.to_numpy(float)
    lag_e, ev = emsd.index.to_numpy(float), emsd.to_numpy(float)
    face, line = S.colors(row.medium, row.size_nominal_nm)
    d0 = S.d0_dls(data, row.size_nominal_nm)
    w = C.WIDTH_IN["half"]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        ax.plot(lag_i, np.where(vals > 0, vals, np.nan), color=IMSD_COLOR, alpha=IMSD_ALPHA, lw=IMSD_LW,
                rasterized=True, zorder=1)
        t = np.logspace(np.log10(XLIM_S[0]), np.log10(XLIM_S[1]), 200)
        ax.plot(t, 4 * d0 * t, color="black", lw=1.2, ls=S.DASH_THEORY, zorder=3)
        ok = ev > 0
        ax.plot(lag_e[ok], ev[ok], "o", ms=3, mfc=face, mec=line, mew=0.6, ls="none", zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*XLIM_S)
        ax.set_ylim(*YLIM_UM2)
        S.add_log_minor_ticks(ax)
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(r"Lag time $\tau$ (s)")
        ax.set_ylabel(r"MSD (µm$^2$)")
        ax.set_title(f"{S.MEDIUM_LABEL[row.medium]}, {S.size_label(data, row.size_nominal_nm)}")
        ax.legend(handles=[Line2D([], [], color=IMSD_COLOR, lw=0.8, label=f"iMSD ({imsd.shape[1]} tracks)"),
                           Line2D([], [], marker="o", ms=3, mfc=face, mec=line, mew=0.6, ls="none", label="eMSD"),
                           Line2D([], [], color="black", lw=1.2, ls=S.DASH_THEORY,
                                  label=r"$4D_0^\mathrm{DLS}\tau$")], loc="upper left")
        C.save_plot(fig, path)
        plt.close(fig)
    pdata = imsd.copy()
    pdata.columns = [f"imsd_track_{c}_um2" for c in pdata.columns]
    pdata.index = pdata.index.astype(float)
    pdata = pdata.join(pd.Series(ev, index=lag_e, name="emsd_um2"), how="outer")
    pdata.insert(0, "theory_4_D0dls_tau_um2", 4 * d0 * pdata.index.to_numpy(float))
    C.write_csv(pdata.rename_axis("lag_s").reset_index(), path.parent / f"{path.name}_plotdaten")
    finite = np.isfinite(vals)
    inside_x = (lag_i >= XLIM_S[0]) & (lag_i <= XLIM_S[1])
    pos = finite & (vals > 0)
    return {"film": row.file, "medium": row.medium, "size_nominal_nm": row.size_nominal_nm,
            "label_dls_nm": row.label_dls_nm, "n_tracks_imsd": imsd.shape[1], "num_tracks_fit": row.num_tracks_fit,
            "n_lags_emsd": len(lag_e), "lag_min_s": float(lag_e.min()), "lag_max_s": float(lag_e.max()),
            "D0_dls_um2_s": d0, "imsd_values": int(finite.sum()), "imsd_values_le_0": int((finite & (vals <= 0)).sum()),
            "imsd_values_outside_axes": int((pos & ~(inside_x[:, None] & (vals >= YLIM_UM2[0]) & (vals <= YLIM_UM2[1]))).sum()),
            "emsd_values_le_0": int((ev <= 0).sum()),
            "emsd_values_outside_axes": int((ok & ((lag_e < XLIM_S[0]) | (lag_e > XLIM_S[1]) | (ev < YLIM_UM2[0])
                                                    | (ev > YLIM_UM2[1]))).sum()),
            "pdf": path.name + ".pdf"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("spt")
    out = C.folder("spt_imsd")
    per_film = out / "je_Film"
    rows, emsd_rows = [], []
    for medium, sizes in SIZES.items():
        for size in sizes:
            for row in S.films(data, medium, size).itertuples():
                name = f"imsd_{medium}_{row.label_dls_nm}nm_{_safe(S.film_name(row.file))}"
                rows.append(plot_film(data, row, per_film / name))
                e = data["curves"][(medium, row.file)]["emsd"]
                emsd_rows.append(pd.DataFrame({"medium": medium, "label_dls_nm": row.label_dls_nm, "film": row.file,
                                               "lag_s": e.index.to_numpy(float), "emsd_um2": e.to_numpy(float)}))
    table = pd.DataFrame(rows)
    C.write_data(table, out / "abb_spt2_imsd_uebersicht", "SPT figure 2: iMSD plots, one per film",
                 notes=("Cached iMSD and eMSD of the pipeline (MSD), unchanged. Axis limits "
                        f"tau {XLIM_S} s, MSD {YLIM_UM2} µm² for every film; values <= 0 or outside are counted.",))
    curves = pd.concat(emsd_rows, ignore_index=True)
    curves.to_csv(out / "abb_spt2_emsd_kurven.csv", index=False, encoding="utf-8-sig")
    print(f"  data   {out / 'abb_spt2_emsd_kurven.csv'} (csv only, {len(curves)} rows)")
    excl = [dict(file=f, step="sizes shown", parameter="SIZES", n_before=1, n_after=0,
                 reason=f"hydrogel {s:g} nm nominal: not requested")
            for f, s in data["files"].loc[(data["files"]["medium"] == "hydrogel")
                                          & ~data["files"]["size_nominal_nm"].isin(SIZES["hydrogel"]),
                                          ["file", "size_nominal_nm"]].itertuples(index=False)]
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "SPT figure 2: films not shown (upstream exclusions: "
                       "00_Daten_pkl/spt_daten_exclusions)")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "model": "MSD (V1 pipeline, E047, E068), cached curves",
                           "xlim_s": XLIM_S, "ylim_um2": YLIM_UM2, "films": len(table),
                           "per_condition": table.groupby(["medium", "label_dls_nm"]).agg(
                               films=("film", "size"), tracks=("n_tracks_imsd", "sum")).reset_index().to_dict("records")})
    print(table.groupby(["medium", "label_dls_nm"]).agg(films=("film", "size"), tracks=("n_tracks_imsd", "sum"),
                                                         outside=("imsd_values_outside_axes", "sum"),
                                                         le0=("imsd_values_le_0", "sum")).to_string())


if __name__ == "__main__":
    main()
