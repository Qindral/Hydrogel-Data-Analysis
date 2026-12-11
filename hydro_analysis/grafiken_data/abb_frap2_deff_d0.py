"""
Grafiken_Data, FRAP figure 2 (user, 2026-12-07/08): D_eff/D0 of 150 kDa FITC-dextran in the hydrogel at 25 mg/mL with
its 95 % confidence interval. Shows how strongly the molecules are hindered. The measured value is shown as measured:
no conversion to another concentration (user, 2026-12-08, E064: "den FRAP-Wert nicht künstlich verschieben", the
text discusses the concentration).

Open decision E063 (ENTSCHEIDUNGEN.md): which FRAP value is shown (FRAP_D_COLUMN). As long as it is None, main() draws
both candidates only as previews into Grafiken_Data/_scratch and writes nothing to 05_FRAP.

Consumer stage: reads only 00_Daten_pkl/frap_daten.pkl (daten_pickeln.py). Values, as in frap_depth_figures.py and
frap_kang_analysis.py: D0 = mean of the QC-passed buffer measurements (water_2 excluded, user 2026-10-06), D_eff/D0 per
QC-passed hydrogel measurement (shallow and deep pooled, user 2026-10-14), mean and 95 % t confidence interval over
these measurements with D0 as a constant (E049 C). Concentration 25 mg/mL as stated by the user (2026-12-07/08);
measurements.csv carries gel_concentration_mg_ml = 20 as a hand-entered column, the raw data hold no concentration
(reported, not changed).
Writes to 05_FRAP (once E063 is decided): abb_frap2_deff_d0.pdf (half), abb_frap2_deff_d0_daten.csv (one row per
measurement and the summary row), abb_frap2_deff_d0.json, abb_frap2_deff_d0_exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hydro_analysis.grafiken_data import _common as C

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_frap2_deff_d0"
FRAP_D_COLUMN = "kang2012_D_kang_um2_s"   # decided by user, 2026-12-08 (E063 B): Kang et al. 2012
QC_GATE = {"D_propagation_um2_s": "qc_propagation", "kang2012_D_kang_um2_s": "kang2012_qc_kang"}   # gates of the sources
METHOD_LABEL = {"D_propagation_um2_s": "propagation", "kang2012_D_kang_um2_s": "Kang et al. 2012"}
C_MEASURED_MG_ML = 25.0       # decided by user, 2026-12-07/08
CI_LEVEL = 0.95               # decided by user, 2026-10-27 (E049 C)
EXCLUDE_IDS = ("water_2",)    # decided by user, 2026-10-06 (97 % saturated pixels)
SAMPLE_TYPE = {"water": "Buffer", "gel": "Hydrogel", "gel_interface": "Hydrogel"}   # as frap_depth_figures.py
COLOR = ("#237735", "#1a5e3c")   # user, 2026-12-09: hydrogel green as abb_frap3 (style guide section 11, marking C)
YLIM = (0.0, 1.1)             # set by Claude: free diffusion (1) and full hindrance (0) both on the axis


def deff_d0(measurements: pd.DataFrame, column: str) -> tuple[dict, pd.DataFrame, list]:
    gate = QC_GATE[column]
    df = measurements[measurements["condition"].isin(SAMPLE_TYPE)].copy()
    excl = [dict(file=r.file, step="excluded by user", parameter="EXCLUDE_IDS", n_before=1, n_after=0,
                 reason=f"{r.measurement_id}: 97 % saturated pixels (user, 2026-10-06)")
            for r in df.itertuples() if r.measurement_id in EXCLUDE_IDS]
    df = df[~df["measurement_id"].isin(EXCLUDE_IDS)]
    df["sample_type"] = df["condition"].map(SAMPLE_TYPE)
    ok = df[gate].fillna(False).astype(bool) & df[column].notna()
    excl += [dict(file=r.file, step=f"QC gate {gate}", parameter=gate, n_before=1, n_after=0,
                  reason=f"{r.measurement_id}: failed {gate}") for r in df[~ok].itertuples()]
    df = df[ok]
    ref = df[df["sample_type"] == "Buffer"]
    if ref.empty:
        raise ValueError(f"No QC-passed buffer measurement for D0 ({column})")
    d0 = float(ref[column].mean())
    gel = df[df["sample_type"] == "Hydrogel"].assign(Deff_D0=lambda x: x[column] / d0)
    v = gel["Deff_D0"].to_numpy()
    n = len(v)
    t = float(stats.t.ppf(0.5 + CI_LEVEL / 2, n - 1))
    half = t * v.std(ddof=1) / np.sqrt(n)
    return ({"column": column, "n": n, "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "t": t,
             "ci_half": float(half), "ci_low": float(v.mean() - half), "ci_high": float(v.mean() + half),
             "D0_um2_s": d0, "D0_ids": list(ref["measurement_id"]), "gel_ids": list(gel["measurement_id"])}, gel, excl)


def plot(summary: dict, path) -> None:
    w = C.WIDTH_IN["half"]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO))
        ax.axhline(1.0, color="0.45", lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.text(0.98, 1.0, r"Buffer, $D_\mathrm{eff} = D_0$", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=8, color="0.35")
        m = summary["mean"]
        ax.errorbar([0], [m], yerr=[[m - summary["ci_low"]], [summary["ci_high"] - m]], fmt="o", mfc=COLOR[0],
                    mec=COLOR[1], ecolor=COLOR[1], zorder=3, **C.ERR_KW)
        ax.set_xticks([0])
        ax.set_xticklabels([f"Hydrogel {C_MEASURED_MG_ML:g} mg/mL"])
        ax.tick_params(axis="x", which="both", top=False, bottom=False)
        ax.set_xlim(-1, 1)
        ax.set_ylim(*YLIM)
        ax.minorticks_on()
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_ylabel(r"Normalised diffusion $D_\mathrm{eff}/D_0$")
        C.save_plot(fig, path)
        plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("frap")
    if FRAP_D_COLUMN is None:
        scratch = C.SAVE_ROOT / "_scratch"
        for column in QC_GATE:
            summary, _, _ = deff_d0(data["measurements"], column)
            plot(summary, scratch / f"{STEM}_preview_{'kang2012' if 'kang' in column else 'propagation'}")
            print(f"  preview {METHOD_LABEL[column]}: D_eff/D0 = {summary['mean']:.4f}, 95 % CI "
                  f"{summary['ci_low']:.4f}-{summary['ci_high']:.4f}, n = {summary['n']}, D0 = {summary['D0_um2_s']:.3f}")
        raise RuntimeError("Final figure not drawn: FRAP_D_COLUMN is the open decision E063 in ENTSCHEIDUNGEN.md; "
                           "previews of both candidates are in Grafiken_Data/_scratch.")

    summary, gel, excl = deff_d0(data["measurements"], FRAP_D_COLUMN)
    out = C.folder("frap")
    plot(summary, out / STEM)
    table = gel[["measurement_id", "file", "condition", "batch", FRAP_D_COLUMN, "Deff_D0"]].copy()
    table = pd.concat([table, pd.DataFrame([{"measurement_id": "mean", "Deff_D0": summary["mean"]},
                                            {"measurement_id": f"{CI_LEVEL:.0%} CI low", "Deff_D0": summary["ci_low"]},
                                            {"measurement_id": f"{CI_LEVEL:.0%} CI high", "Deff_D0": summary["ci_high"]}])],
                      ignore_index=True)
    C.write_data(table, out / f"{STEM}_daten", f"FRAP: D_eff/D0 at {C_MEASURED_MG_ML:g} mg/mL ({METHOD_LABEL[FRAP_D_COLUMN]})",
                 notes=(f"Column {FRAP_D_COLUMN}, n = {summary['n']}, D0 = {summary['D0_um2_s']:.3f} µm²/s "
                        f"({', '.join(summary['D0_ids'])}), {CI_LEVEL:.0%} t CI, D0 constant (E049 C).",))
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "FRAP figure 2: measurements not used")
    C.sidecar(out / STEM, {"source": str(C.PKL["frap"]), "summary": summary, "concentration_mg_ml": C_MEASURED_MG_ML,
                           "conversion": "none (user, 2026-12-08, E064)"})


if __name__ == "__main__":
    main()
