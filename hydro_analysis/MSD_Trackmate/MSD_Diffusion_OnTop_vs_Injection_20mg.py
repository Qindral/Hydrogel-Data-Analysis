"""
Diffusion coefficient D and exponent n of the 20 mg/mL C16 hydrogel, chamber
type A (on top) vs. B (injection) (user, 2026-12-09), per particle size, with
50 nm as the size requested separately.

Consumer stage, reads only:
  - cache/uncorrected_powerlaw/msd_20mg_files.pkl  V1, 4 D tau^n over 6 lags
    (run_spt_uncorrected_powerlaw.py), main result after E068;
  - cache/v3_powerlaw_locerror/msd_20mg_files.pkl  V3, 4 D tau^n + 4 sigma^2, sigma of
    the immobilised particles (MSD_FromTrackmate_20mg_V3_locerror_immob.py), appendix
    after E068.
Group of a file = first letter of the chamber token in its name (core.io.
parse_chamber_day_repeat, e.g. "A2" -> A, "B4" -> B); a file without chamber token
stops the run. Per size and group: number of files, tracks in the fits, the weighted
mean of D and n with weight num_tracks_fit and the weighted standard error with Kish
effective sample size (core.analysis.weighted_mean_and_err, the per-size average of the
pipeline, E002 A), and the ratio B / A of the weighted means (no error, no test).
Nothing is refitted and no trajectories are pooled.

Writes to OUT_PATH: ontop_vs_injection_per_file.csv, ontop_vs_injection_summary.csv,
ontop_vs_injection_exclusions.csv, and per fit one figure (D per file at its group,
weighted mean with standard error, marker shape = measurement day), V1:
d_ontop_vs_injection_hydrogel.pdf, V3: d_ontop_vs_injection_hydrogel_locerror.pdf.

Upstream data handling (msd_pipeline.py): one analysis per movie (E031), fps rule
(E003 A), edge-artifact removal (E001 A), drift subtraction at >= 30 tracks per frame
(E009 B), 10-frame filter.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from hydro_analysis.core.io import get_dls_labels, parse_chamber_day_repeat
from hydro_analysis.core.analysis import weighted_mean_and_err
from hydro_analysis.MSD_Trackmate.MSD_perfile_D0 import RESULTS
from hydro_analysis.MSD_Trackmate.Validation_Claude.Correlations import SIZE_COLORS

# ── Configuration ──────────────────────────────────────────────────────────────
CACHE_DIR = Path(__file__).parent / "cache"
FITS = {   # E068, decided by user, 2026-12-08: V1 main result, V3 appendix
    "v1": {"cache": CACHE_DIR / "uncorrected_powerlaw" / "msd_20mg_files.pkl", "model_id": "powerlaw",
           "figure": "d_ontop_vs_injection_hydrogel.pdf", "label": r"$4D\tau^n$"},
    "v3": {"cache": CACHE_DIR / "v3_powerlaw_locerror" / "msd_20mg_files.pkl", "model_id": "tau_minus_tE_over_3",
           "figure": "d_ontop_vs_injection_hydrogel_locerror.pdf", "label": r"$4D\tau^n + 4\sigma^2$"},
}
GROUPS = {"A": "On top (A)", "B": "Injection (B)"}   # user, 2026-12-09
WEIGHT_KEY = "num_tracks_fit"                        # E002 A, as msd_pipeline.WEIGHT_KEY
OUT_PATH = RESULTS / "SPT" / "ontop_vs_injection"
STYLE = Path(__file__).resolve().parents[1] / "thesis.mplstyle"
FIG_W, FIG_H = 6.30, 6.30 / 1.42 / 1.6               # width class full, two panels side by side
DAY_MARKERS = {1: "o", 2: "s"}                       # measurement day -> marker
POINT_ALPHA = 0.6


def group_of(base_name: str) -> str:
    chamber = parse_chamber_day_repeat(base_name)["chamber"]
    if not chamber or chamber[0] not in GROUPS:
        raise ValueError(f"{base_name}: no chamber token A.. or B.. in the file name")
    return chamber[0]


def per_file_table(results: dict, fit_key: str, labels: dict) -> pd.DataFrame:
    rows = []
    for rd in sorted(results.values(), key=lambda r: (r["particle_size_nm"], r["base_name"])):
        fit = rd["fit_results_MSD"]
        if fit.get("model_id") != FITS[fit_key]["model_id"]:
            raise ValueError(f"{rd['base_name']}: model {fit.get('model_id')!r}, expected {FITS[fit_key]['model_id']!r}")
        meta = parse_chamber_day_repeat(rd["base_name"])
        rows.append({"fit": fit_key, "file": rd["base_name"], "size_nominal_nm": rd["particle_size_nm"],
                     "label_dls_nm": labels[rd["particle_size_nm"]], "group": group_of(rd["base_name"]),
                     "chamber": meta["chamber"], "day": meta["day"], "repeat": meta["repeat"],
                     "num_tracks_fit": rd[WEIGHT_KEY], "D_um2_per_s": fit["D_um2_per_s"],
                     "D_error": fit["D_error"], "exponent": fit["exponent"],
                     "exponent_error": fit["exponent_error"], "sigma_loc_nm_in_fit": fit["sigma_loc_nm"]
                     if fit_key == "v3" else np.nan})
    return pd.DataFrame(rows)


def summary_table(results: dict, per_file: pd.DataFrame, fit_key: str) -> pd.DataFrame:
    by_name = {rd["base_name"]: rd for rd in results.values()}
    rows = []
    for (size, label), sub in per_file.groupby(["size_nominal_nm", "label_dls_nm"]):
        means = {}
        for g in GROUPS:
            part = sub[sub["group"] == g]
            entries = [by_name[f] for f in part["file"]]
            w = part["num_tracks_fit"].to_numpy(float)
            D, D_se = weighted_mean_and_err(entries, "D_um2_per_s", w) if entries else (np.nan, np.nan)
            n, n_se = weighted_mean_and_err(entries, "exponent", w) if entries else (np.nan, np.nan)
            means[g] = (D, n)
            rows.append({"fit": fit_key, "size_nominal_nm": size, "label_dls_nm": label, "group": g,
                         "n_files": len(part), "sum_num_tracks_fit": int(w.sum()),
                         "days": ", ".join(f"{d} d: {c}" for d, c in part["day"].value_counts().sort_index().items()),
                         "D_weighted_um2_per_s": D, "D_weighted_se": D_se,
                         "D_min": part["D_um2_per_s"].min(), "D_max": part["D_um2_per_s"].max(),
                         "exponent_weighted": n, "exponent_weighted_se": n_se})
        for r in rows[-len(GROUPS):]:
            r["D_ratio_B_over_A"] = means["B"][0] / means["A"][0]
            r["exponent_diff_B_minus_A"] = means["B"][1] - means["A"][1]
    return pd.DataFrame(rows)


def plot_groups(per_file: pd.DataFrame, summary: pd.DataFrame, fit_label: str, out_file: Path) -> None:
    sizes = sorted(per_file["size_nominal_nm"].unique())
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, len(sizes), figsize=(FIG_W, FIG_H), layout="constrained")
        for ax, size in zip(np.atleast_1d(axes), sizes):
            base, dark = SIZE_COLORS[float(size)]
            sub = per_file[per_file["size_nominal_nm"] == size]
            for x, g in enumerate(GROUPS):
                part = sub[sub["group"] == g]
                for day, dpart in part.groupby("day"):
                    ax.scatter(np.full(len(dpart), x), dpart["D_um2_per_s"], s=16, marker=DAY_MARKERS[int(day)],
                               facecolor=base, edgecolor=dark, linewidth=0.6, alpha=POINT_ALPHA, zorder=3)
                s = summary[(summary["size_nominal_nm"] == size) & (summary["group"] == g)].iloc[0]
                ax.errorbar(x + 0.18, s["D_weighted_um2_per_s"], yerr=s["D_weighted_se"], fmt="_", markersize=8,
                            color="black", elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=4)
            ax.set_xticks(range(len(GROUPS)), [f"{GROUPS[g]}\n{int((sub['group'] == g).sum())} files" for g in GROUPS])
            ax.tick_params(axis="x", which="both", top=False, bottom=False)
            ax.set_xlim(-0.5, len(GROUPS) - 0.5)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{sub['label_dls_nm'].iloc[0]} nm", fontsize=9, fontweight="semibold")
            ax.set_ylabel(r"Diffusion coefficient $D$ (µm$^2$ s$^{-n}$)")
        handles = [Line2D([0], [0], linestyle="none", marker=m, markersize=4, markerfacecolor="white",
                          markeredgecolor="black", markeredgewidth=0.6, label=f"File, day {d}")
                   for d, m in DAY_MARKERS.items() if d in set(per_file["day"])]
        handles.append(Line2D([0], [0], color="black", marker="_", markersize=8, linewidth=0.8,
                              label=f"Weighted mean ± SE, fit {fit_label}"))
        np.atleast_1d(axes)[0].legend(handles=handles, loc="upper right")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file)
        plt.close(fig)


def test_group_average_synthetic() -> None:
    """Weighted mean and Kish standard error of two synthetic groups with known values."""
    D = np.array([1.0, 2.0, 4.0])
    w = np.array([10.0, 30.0, 60.0])
    entries = [{"fit_results_MSD": {"D_um2_per_s": d}} for d in D]
    mean, se = weighted_mean_and_err(entries, "D_um2_per_s", w)
    true_mean = float(np.sum(w * D) / w.sum())
    n_eff = w.sum() ** 2 / np.sum(w ** 2)
    true_se = float(np.sqrt(np.sum(w * (D - true_mean) ** 2) / w.sum() / n_eff))
    print(f"Synthetic test: weighted mean {mean:.6f} (true {true_mean:.6f}), SE {se:.6f} (true {true_se:.6f})")
    for name, g in (("A2_2d_01", "A"), ("B4_1d_02", "B"), ("20nm_1d_B3_06_processed", "B")):
        assert group_of(name) == g, name
    print("Synthetic test: chamber groups A2_2d_01 -> A, B4_1d_02 -> B, 20nm_1d_B3_06_processed -> B")


def main() -> None:
    test_group_average_synthetic()
    labels = get_dls_labels()
    per_files, summaries = [], []
    for key, cfg in FITS.items():
        if not cfg["cache"].exists():
            raise FileNotFoundError(f"Kein Cache gefunden: {cfg['cache']}; bitte zuerst das Compute-Skript ausführen.")
        with open(cfg["cache"], "rb") as f:
            results = pickle.load(f)
        pf = per_file_table(results, key, labels)
        sm = summary_table(results, pf, key)
        plot_groups(pf, sm, cfg["label"], OUT_PATH / cfg["figure"])
        per_files.append(pf)
        summaries.append(sm)
        print(f"\n── {key}: {cfg['cache'].name} ({len(results)} Dateien) ──")
        print(sm[["label_dls_nm", "group", "n_files", "sum_num_tracks_fit", "days", "D_weighted_um2_per_s",
                  "D_weighted_se", "D_min", "D_max", "exponent_weighted", "exponent_weighted_se",
                  "D_ratio_B_over_A"]].to_string(index=False))
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    pd.concat(per_files).to_csv(OUT_PATH / "ontop_vs_injection_per_file.csv", index=False, encoding="utf-8-sig")
    pd.concat(summaries).to_csv(OUT_PATH / "ontop_vs_injection_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(columns=["file", "step", "parameter", "n_before", "n_after", "reason"]).to_csv(
        OUT_PATH / "ontop_vs_injection_exclusions.csv", index=False, encoding="utf-8-sig")
    print(f"\nAusgabe: {OUT_PATH}")


if __name__ == "__main__":
    main()
