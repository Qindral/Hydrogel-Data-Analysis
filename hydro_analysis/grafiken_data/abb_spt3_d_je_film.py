"""
Grafiken_Data, SPT figure 3 (user, 2026-12-09): boxplot of D per trajectory, x axis = single films, hydrogel
(20 mg/mL) films grouped by loading (surface loading, injection), 35 and 50 nm (DLS labels), and one buffer film per
size. Shows whether the spread in the gel lies mainly between films (gels) or within a film.

Consumer stage: reads only 00_Daten_pkl/spt_daten.pkl (daten_pickeln.spt). D per trajectory = per-track fit of the
model "MSD" 4 D tau^n over 6 lags (V1) (registry row "Per-track MSD fits"); every track of the pickle is in its box.
Loading group = first letter of the chamber token in the film name (A = surface loading / on top, B = injection,
user 2026-12-09; as MSD_Diffusion_OnTop_vs_Injection_20mg.py). Films ordered by chamber, day and repeat inside a group.
Buffer film per size: BUFFER_FILM_RULE (PROPOSED, not approved): the buffer film of that size with the most per-track
fits; the other buffer films are listed in the exclusion log as "not shown".
Boxes (matplotlib boxplot): median, quartiles, whiskers to the last point within 1.5 IQR, every point beyond drawn
as a dot (no point is hidden). Buffer box in the base colour of the size, hydrogel boxes in the dark colour with
cross-hatch (style guide section 11).
Test (E070 B, user 2026-12-09: "P-Wert"): Kruskal-Wallis test over the hydrogel films of a size on D per track
(scipy.stats.kruskal, every hydrogel film of the size with all its tracks, the buffer film not included, loading not a
factor); H, degrees of freedom and p in the panel and in abb_spt3_d_je_film_test.csv. Checked first on synthetic
groups with a known answer (test_kruskal_synthetic: equal distributions and shifted distributions, fixed seed).
Writes to 11_SPT_Filmvarianz: abb_spt3_d_je_film.pdf (full width, one row per size), abb_spt3_d_je_film_daten.csv
(one row per film: N tracks, median and quartiles of D), abb_spt3_d_je_film_test.csv,
abb_spt3_d_je_film_plotdaten.csv (D of every track drawn), abb_spt3_d_je_film.json, abb_spt3_d_je_film_exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal

from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.grafiken_data import _spt as S

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_spt3_d_je_film"
BUFFER_FILM_RULE = "most per-track fits"   # PROPOSED, not approved: user asked for one buffer film per size
WHIS = 1.5                                 # matplotlib default whisker length (IQR), every point beyond is drawn
HEIGHT_IN = 5.0                            # set by Claude: two rows in full width with rotated film labels
BOX_ALPHA = 0.8
SYNTH_SEED = 20261209


def test_kruskal_synthetic() -> pd.DataFrame:
    """Known answers: films drawn from one log-normal distribution give no small p (p uniform under H0, here checked
    > 0.01 for a fixed seed); films with shifted medians (factor 3) give p < 1e-6. Nothing is saved."""
    rng = np.random.default_rng(SYNTH_SEED)
    sizes = [3, 8, 20, 50, 120, 300]
    same = [rng.lognormal(0.0, 1.0, n) for n in sizes]
    shifted = [rng.lognormal(np.log(3.0) * (k % 2), 1.0, n) for k, n in enumerate(sizes)]
    rows = []
    for name, groups, ok in (("same distribution", same, lambda p: p > 0.01),
                             ("medians differ by factor 3", shifted, lambda p: p < 1e-6)):
        h, p = kruskal(*groups)
        rows.append({"case": name, "groups": len(groups), "H": h, "p": p, "passed": bool(ok(p))})
    df = pd.DataFrame(rows)
    print("Synthetic check of the Kruskal-Wallis test:\n" + df.to_string(index=False))
    if not df["passed"].all():
        raise AssertionError("Synthetic Kruskal-Wallis check failed")
    return df


def p_text(p: float) -> str:
    if p == 0.0:
        return r"$p$ < 10$^{-300}$"
    if p >= 1e-3:
        return rf"$p$ = {p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return rf"$p$ = {m} × 10$^{{{int(e)}}}$"


def film_label(row: pd.Series) -> str:
    """Buffer: film name; hydrogel: chamber, day and repeat of the film name (core.io.parse_chamber_day_repeat)."""
    if row["medium"] == "buffer":
        return S.film_name(row["file"])
    rep = row["repeat"]
    return f"{row['chamber']} {int(row['day'])}d" + ("" if pd.isna(rep) else f" {int(rep):02d}")


def ordered_films(data: dict, size: float) -> tuple[list, list]:
    buf = S.films(data, "buffer", size)
    counts = S.track_fits(data, "buffer", size).groupby("file").size()
    best = counts.idxmax()
    excl = [dict(file=f, step="buffer film shown", parameter="BUFFER_FILM_RULE", n_before=1, n_after=0,
                 reason=f"{S.size_label(data, size)}: one buffer film per size (user), shown: {S.film_name(best)} "
                        f"({BUFFER_FILM_RULE}, {counts[best]} tracks); this film {counts.get(f, 0)} tracks")
            for f in buf["file"] if f != best]
    hyd = S.films(data, "hydrogel", size).sort_values(["group", "chamber", "day", "repeat"])
    return [buf[buf["file"] == best].iloc[0]] + [r for _, r in hyd.iterrows()], excl


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("spt")
    out = C.folder("spt_films")
    synth = test_kruskal_synthetic()
    rows, excl, tests, per_track = [], [], [], []
    with C.style():
        fig, axes = plt.subplots(2, 1, figsize=(C.WIDTH_IN["full"], HEIGHT_IN), layout="constrained")
        for ax, size, letter in zip(axes, S.HYDROGEL_SIZES, "AB"):
            films, e = ordered_films(data, size)
            excl += e
            values, labels, colours = [], [], []
            for r in films:
                d = S.track_fits(data, r["medium"], size)
                v = d.loc[d["file"] == r["file"], "D_um2_per_s"].to_numpy(float)
                if len(v) == 0:
                    raise ValueError(f"{r['file']}: no per-track fit")
                values.append(v)
                labels.append(film_label(r))
                colours.append(S.colors(r["medium"], size))
                per_track.append(pd.DataFrame({"size_dls_nm": data["dls"]["labels"][size], "medium": r["medium"],
                                               "film": r["file"], "label": film_label(r),
                                               "group": r.get("group") if r["medium"] == "hydrogel" else "",
                                               "particle_id": d.loc[d["file"] == r["file"], "particle_id"].to_numpy(),
                                               "D_um2_s": v}))
                rows.append({"size_dls_nm": data["dls"]["labels"][size], "medium": r["medium"], "film": r["file"],
                             "group": r.get("group") if r["medium"] == "hydrogel" else "",
                             "label": labels[-1], "N_tracks": len(v), "median_D": float(np.median(v)),
                             "q25_D": float(np.quantile(v, 0.25)), "q75_D": float(np.quantile(v, 0.75)),
                             "min_D": float(v.min()), "max_D": float(v.max())})
            hyd = [v for v, f in zip(values, films) if f["medium"] == "hydrogel"]
            h, p = kruskal(*hyd)
            tests.append({"size_dls_nm": data["dls"]["labels"][size], "test": "Kruskal-Wallis (scipy.stats.kruskal)",
                          "variable": "D per track", "films": len(hyd), "tracks": int(sum(len(v) for v in hyd)),
                          "H": float(h), "dof": len(hyd) - 1, "p": float(p)})
            pos = np.arange(len(values))
            bp = ax.boxplot(values, positions=pos, widths=0.6, whis=WHIS, patch_artist=True, showfliers=True,
                            medianprops=dict(color="black", lw=1.2),
                            whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                            flierprops=dict(marker="o", ms=2, mew=0.4, alpha=0.6))
            for k, (face, line) in enumerate(colours):
                box = bp["boxes"][k]
                box.set_facecolor(face)
                box.set_alpha(BOX_ALPHA)
                box.set_edgecolor(line)
                box.set_linewidth(0.8)
                if films[k]["medium"] == "hydrogel":
                    S.hatch_patch(box, line)
                for part in (bp["whiskers"][2 * k], bp["whiskers"][2 * k + 1], bp["caps"][2 * k], bp["caps"][2 * k + 1]):
                    part.set_color(line)
                bp["fliers"][k].set_markerfacecolor(face)
                bp["fliers"][k].set_markeredgecolor(line)
            ax.set_yscale("log")
            S.add_log_minor_ticks(ax)
            ax.set_xticks(pos)
            ax.set_xticklabels(labels, rotation=90)
            ax.tick_params(axis="x", which="both", top=False, bottom=False)
            ax.set_xlim(-0.7, len(values) - 0.3)
            ax.set_ylabel(r"$D$ per track (µm$^2$ s$^{-n}$)")
            groups = [f["group"] if f["medium"] == "hydrogel" else "buffer" for f in films]
            bounds = [k for k in range(1, len(groups)) if groups[k] != groups[k - 1]]
            for b in bounds:
                ax.axvline(b - 0.5, color="0.6", lw=0.6, zorder=0)
            ylo, yhi = ax.get_ylim()
            ax.set_ylim(ylo, yhi * 8)
            starts = [0] + bounds
            ends = bounds + [len(groups)]
            for s0, s1 in zip(starts, ends):
                g = groups[s0]
                text = S.MEDIUM_LABEL["buffer"] if g == "buffer" else f"Hydrogel, {S.GROUP_LABEL[g].lower()}"
                ax.text((s0 + s1 - 1) / 2, 0.97, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
            ax.set_title(S.size_label(data, size), loc="left")
            ax.set_title(f"Kruskal-Wallis over the {len(hyd)} hydrogel films: " + p_text(p), loc="right", fontsize=8,
                         fontweight="normal")
            ax.text(-0.01, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
        axes[1].set_xlabel("Film")
        C.save_plot(fig, out / STEM)
        plt.close(fig)
    table = pd.DataFrame(rows)
    C.write_data(table, out / f"{STEM}_daten", "SPT figure 3: D per track, per film",
                 notes=("Per-track fits MSD (4 D tau^n) over 6 lags, all tracks of spt_daten.pkl. group A = surface "
                        f"loading, B = injection (user 2026-12-09). Buffer film per size: {BUFFER_FILM_RULE} (PROPOSED).",
                        "Kruskal-Wallis test over the hydrogel films per size (E070 B): abb_spt3_d_je_film_test."))
    test_table = pd.DataFrame(tests)
    C.write_data(test_table, out / f"{STEM}_test", "SPT figure 3: Kruskal-Wallis test over the hydrogel films (E070 B)",
                 notes=("H0: D per track has the same distribution in every hydrogel film of the size. Buffer film "
                        "not included; every hydrogel film with all its tracks; loading group not a factor.",))
    C.write_csv(pd.concat(per_track, ignore_index=True), out / f"{STEM}_plotdaten")
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "SPT figure 3: films not shown")
    C.sidecar(out / STEM, {"source": str(C.PKL["spt"]), "buffer_film_rule": BUFFER_FILM_RULE + " (PROPOSED)",
                           "whis": WHIS, "test": test_table.to_dict("records"),
                           "synthetic_check": synth.to_dict("records"),
                           "films": table.to_dict("records")})
    print(test_table.to_string(index=False))
    print(table.groupby(["size_dls_nm", "medium", "group"]).agg(films=("film", "size"), tracks=("N_tracks", "sum")).to_string())


if __name__ == "__main__":
    main()
