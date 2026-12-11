"""
Grafiken_Data, SPT figure 4 (user, 2026-12-09): histograms of D (log axis) and of n per trajectory, buffer and
hydrogel (20 mg/mL) overlaid, one column for 35 nm and one for 50 nm (DLS labels).

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt). D and n per trajectory are the per-track
fits of the model "MSD" 4 D tau^n over 6 lags (V1) (registry row "Per-track MSD fits"; cache/uncorrected_powerlaw/
track_length_bias_*.pkl); tracks whose fit was left out upstream are in 00_Daten_pkl/spt_daten_exclusions. Every
track of the pickle is counted, nothing is excluded here.
Histograms (style guide section 8): N_BINS bins with the same edges for buffer and hydrogel in each panel, D bins
equally spaced in log10 D over the range of both media, n bins equally spaced over the range of both media;
y = fraction of the tracks of the medium per bin (weights 1/N; the bins have equal width in log10 D or in n, so the
fractions are comparable between bins and media with different numbers of tracks); buffer filled in the base
colour of the size, hydrogel in the dark colour with cross-hatch, alpha 0.6, edge 0.5 pt.
Writes to 12_SPT_Verteilungen_D_n: abb_spt4_histogramme_d_n.pdf (full width, 2 x 2 panels),
abb_spt4_histogramme_d_n_statistik.csv (N, median, quartiles per medium and size),
abb_spt4_histogramme_d_n_plotdaten_tracks.csv (D and n of every track), abb_spt4_histogramme_d_n_plotdaten_bins.csv
(bin edges and fraction per bin, per panel and medium), abb_spt4_histogramme_d_n.json,
abb_spt4_histogramme_d_n_exclusions.csv (none).
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt4_histogramme_d_n"
N_BINS = 40                    # style guide section 8: 25-60 bins; set by Claude
ALPHA = 0.6                    # style guide section 8 (overlay)
HEIGHT_IN = 4.2                # set by Claude: two rows in full width
HEADROOM = 1.45                # set by Claude: y range above the highest bar, for the legend
QUANTITIES = {"D_um2_per_s": (r"Diffusion coefficient $D$ (µm$^2$ s$^{-n}$)", True),
              "exponent": (r"Anomalous exponent $n$", False)}


def edges(values: np.ndarray, log: bool) -> np.ndarray:
    if log:
        if (values <= 0).any():
            raise ValueError("D <= 0 cannot be binned on a log axis")
        return np.logspace(np.log10(values.min()), np.log10(values.max()), N_BINS + 1)
    return np.linspace(values.min(), values.max(), N_BINS + 1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("spt")
    out = C.folder("spt_hist")
    stats, binning, bins_rows = [], {}, []
    with C.style():
        fig, axes = plt.subplots(2, 2, figsize=(C.WIDTH_IN["full"], HEIGHT_IN), layout="constrained")
        for j, size in enumerate(S.HYDROGEL_SIZES):
            for i, (col, (xlabel, log)) in enumerate(QUANTITIES.items()):
                ax = axes[i, j]
                vals = {m: S.track_fits(data, m, size)[col].to_numpy(float) for m in S.MEDIA}
                e = edges(np.concatenate(list(vals.values())), log)
                binning[f"{S.size_label(data, size)} {col}"] = {"edges": e.tolist(), "log": log}
                for m in S.MEDIA:
                    face, line = S.colors(m, size)
                    frac, _, patches = ax.hist(vals[m], bins=e, weights=np.full(len(vals[m]), 1 / len(vals[m])),
                                            histtype="stepfilled", alpha=ALPHA,
                                            facecolor=face, edgecolor=line, linewidth=0.5, zorder=2 if m == "buffer" else 3)
                    if m == "hydrogel":
                        for p in patches:
                            S.hatch_patch(p, line)
                    v = vals[m]
                    bins_rows.append(pd.DataFrame({"panel": "ABCD"[2 * i + j], "size_dls_nm": data["dls"]["labels"][size],
                                                   "quantity": col, "medium": m, "bin_left": e[:-1], "bin_right": e[1:],
                                                   "fraction_of_tracks": frac, "count": np.round(frac * len(v)).astype(int)}))
                    stats.append({"size_dls_nm": data["dls"]["labels"][size], "medium": m, "quantity": col, "N": len(v),
                                  "median": float(np.median(v)), "q25": float(np.quantile(v, 0.25)),
                                  "q75": float(np.quantile(v, 0.75)), "min": float(v.min()), "max": float(v.max())})
                if log:
                    ax.set_xscale("log")
                    S.add_log_minor_ticks(ax)
                    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                else:
                    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
                    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
                ax.set_xlim(e[0], e[-1])
                ax.set_ylim(0, HEADROOM * ax.get_ylim()[1])   # room for the legend above the bars
                ax.set_xlabel(xlabel)
                ax.set_ylabel("Fraction of tracks")
                if i == 0:
                    ax.set_title(S.size_label(data, size))
                ax.text(-0.02, 1.0, "ABCD"[2 * i + j], transform=ax.transAxes, fontsize=10,
                        fontweight="bold", ha="right", va="bottom")
                face_b, line_b = S.colors("buffer", size)
                face_h, line_h = S.colors("hydrogel", size)
                hatch = Patch(facecolor=face_h, alpha=ALPHA, lw=0.5, label=S.MEDIUM_LABEL["hydrogel"])
                S.hatch_patch(hatch, line_h)
                ax.legend(handles=[Patch(facecolor=face_b, edgecolor=line_b, alpha=ALPHA, lw=0.5,
                                         label=S.MEDIUM_LABEL["buffer"]), hatch],
                          loc="upper left")
        C.save_plot(fig, out / STEM)
        plt.close(fig)
    table = pd.DataFrame(stats)
    C.write_data(table, out / f"{STEM}_statistik", "SPT figure 4: per-track D and n, buffer and hydrogel",
                 notes=("Per-track fits MSD (4 D tau^n) over 6 lags; every track of spt_daten.pkl; D in µm² s^-n.",))
    C.write_csv(pd.concat(bins_rows, ignore_index=True), out / f"{STEM}_plotdaten_bins")
    tracks = pd.concat([S.track_fits(data, m, s).assign(size_dls_nm=data["dls"]["labels"][s])
                        for s in S.HYDROGEL_SIZES for m in S.MEDIA], ignore_index=True)
    C.write_csv(tracks[["medium", "size_dls_nm", "file", "particle_id", "track_length_frames", "D_um2_per_s",
                        "exponent"]], out / f"{STEM}_plotdaten_tracks")
    C.write_exclusions([], out / f"{STEM}_exclusions", "SPT figure 4: tracks not shown (none; upstream exclusions: "
                       "00_Daten_pkl/spt_daten_exclusions)")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "n_bins": N_BINS, "y": "fraction of tracks (weights 1/N)",
                           "binning": binning,
                           "statistics": table.to_dict("records")})
    print(table[["size_dls_nm", "medium", "quantity", "N", "median", "q25", "q75"]].to_string(index=False))


if __name__ == "__main__":
    main()
