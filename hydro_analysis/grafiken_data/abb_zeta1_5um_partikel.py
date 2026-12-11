"""
Grafiken_Data, zeta potential of the 5 µm colloidal particles used as FluidFM probes (BSA-modified, PEG-modified,
uncoated; Kalliope, Nov 2024). User, 2026-12-08: save the zeta potential of the 5 µm particles; the user suspects this
measurement to be faulty. There is no zeta measurement of the hydrogel.

Consumer stage: reads only 00_Daten_pkl/zeta_5um_daten.pkl (daten_pickeln.py). Every zeta measurement is one point at
the x position of its coating (no offset, no jitter), as the reference figure of litesizer_zeta_potential.py (Abb34):
no mean marker, no averaging, nothing excluded. The marker gives the measurement day; conductivity, series name and
time of every point are in the data table.
Writes to 06_Partikel_Gel_Wechselwirkung: abb_zeta1_5um_partikel.pdf (half), abb_zeta1_5um_partikel_daten.csv,
abb_zeta1_5um_partikel.json, abb_zeta1_5um_partikel_exclusions.csv (empty: every zeta measurement is shown).
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

from hydro_analysis.grafiken_data import _common as C

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_zeta1_5um_partikel"
ORDER = ("BSA", "PEG", "Uncoated")       # order of the user's request
LABELS = {"BSA": "BSA-modified", "PEG": "PEG-modified", "Uncoated": "Uncoated"}
COLOR = ("#3B6E8C", "#2A4F66")           # style guide section 11, single series (base, dark)
MARKERS = {"2024-11-07": "D", "2024-11-14": "o"}   # set by Claude: one marker per measurement day
POINT_ALPHA = 0.6                        # as litesizer_zeta_potential.py


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("zeta5")
    z = data["zeta"].copy()
    unknown = set(z["coating"]) - set(ORDER)
    if unknown or set(z["date"]) - set(MARKERS):
        raise ValueError(f"Coatings {unknown} or days {set(z['date']) - set(MARKERS)} have no position or marker")
    out = C.folder("interaction")
    w = C.WIDTH_IN["half"]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO), layout="constrained")
        ax.axhline(0, color="0.65", lw=0.6, zorder=0)
        for i, cat in enumerate(ORDER):
            for day, marker in MARKERS.items():
                v = z.loc[(z["coating"] == cat) & (z["date"] == day), "zeta_mV"]
                ax.scatter([i] * len(v), v, s=16, marker=marker, facecolors=COLOR[0], edgecolors=COLOR[1],
                           linewidths=0.6, alpha=POINT_ALPHA, zorder=3)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([LABELS[c] for c in ORDER])
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel(r"Zeta potential $\zeta$ (mV)")
        ax.legend(handles=[Line2D([], [], ls="none", marker=m, ms=4, mfc=COLOR[0], mec=COLOR[1], mew=0.6,
                                  alpha=POINT_ALPHA, label=d) for d, m in MARKERS.items()], loc="lower left")
        C.save_plot(fig, out / STEM)
        plt.close(fig)

    C.write_data(z.drop(columns=["source_part"]), out / f"{STEM}_daten",
                 "Zeta potential of the 5 µm particles, every measurement shown",
                 notes=("Instrument values per measurement (Kalliope .apkw), unchanged. The user suspects this "
                        "measurement to be faulty (2026-12-08).",))
    C.write_exclusions([], out / f"{STEM}_exclusions", "Zeta 5 µm figure: measurements not shown (none)")
    C.sidecar(out / STEM, {"source": str(C.PKL["zeta5"]), "n_per_coating_and_day":
                           {f"{k[0]} {k[1]}": int(n) for k, n in z.groupby(["coating", "date"]).size().items()},
                           "processing": "none", "remark": "user suspects the measurement to be faulty (2026-12-08)"})
    print("Zeta 5 µm figure: " + ", ".join(f"{k[0]} {k[1]}: {n}" for k, n in z.groupby(["coating", "date"]).size().items()))


if __name__ == "__main__":
    main()
