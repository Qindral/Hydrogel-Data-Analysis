"""
Grafiken_Data, rheology figure (user, 2026-12-07): G' and G'' against gel age (4, 9, 13, 20 d), with the mesh size
xi_rheo = (k_B T / G')^(1/3) on a second axis. Shows how stiff the gel is, how that changes with age, which mesh size
follows, and which G' belongs to the 17.5 nm of Data.tex.

Consumer stage: reads only 00_Daten_pkl/rheologie_daten.pkl (daten_pickeln.py, run that first; its source is
Rheology/cache/rheo_hyd20_results.pkl of Rheo_Hyd20_Compute.py). Nothing is refitted.
Data basis, unchanged from rheo_hyd20_key_figures.py (E008, E025-E028, user 2026-10-08):
  - frequency sweeps of the "qc_filtered" selection only (runs with axial_force, presheared, cracks, group_outlier or
    FAIL left out; listed in the exclusion log);
  - G' = Gp_rep_Pa, the log-log window fit evaluated at 0.5 Hz; G'' = Gpp_0p5Hz_interp_Pa, log-log interpolation at
    0.5 Hz (Rheo_Hyd20_Compute.py);
  - every run is one point at its real age, no means (as fig2_stability_gp_vs_age.pdf, E028);
  - 17.5 nm = affine mesh size averaged over the 4 qc_filtered specimens younger than 10 d (table4_mesh_size.csv,
    mesh_pooled in the pickle); the G' belonging to it is k_B T / xi^3 at the mean temperature of these specimens and is
    drawn as a horizontal line.
Second axis: xi_rheo = (k_B T / G')^(1/3) (core.physics.calculate_network_mesh_size, front factor 1) at the mean
temperature of the shown runs (all 298.15 K within 0.01 K); it is a scale of the G' axis and does not apply to G''.
Writes to 07_Rheologie: abb_rheo1_moduln_gelalter.pdf (narrow), abb_rheo1_moduln_gelalter_daten.csv (one row per
run: G', G'', xi), abb_rheo1_moduln_gelalter.json, abb_rheo1_moduln_gelalter_exclusions.csv.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from hydro_analysis.core.physics import BOLTZMANN_CONSTANT, calculate_network_mesh_size
from hydro_analysis.grafiken_data import _common as C
from hydro_analysis.Rheology.rheo_hyd20_key_figures import COLOR_GP, COLOR_GPP, POINT_ALPHA

# ── Configuration ──────────────────────────────────────────────────────────────
STEM = "abb_rheo1_moduln_gelalter"
WIDTH = "narrow"                        # set by Claude (style guide width class)
XI_TICKS_NM = (10, 12, 15, 20, 25, 30)  # set by Claude, ticks of the second axis
COLOR_REF = "#555555"                   # COLOR_REFERENCE of rheo_hyd20_key_figures.py


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = C.load_pkl("rheo")
    fs = data["frequency_sweeps"]
    shown = fs[fs["in_statistics"] & fs["Gp_rep_Pa"].notna()].copy()
    if shown["Gpp_0p5Hz_interp_Pa"].isna().any():
        raise ValueError("Runs without G'' at 0.5 Hz: " + ", ".join(shown.loc[shown["Gpp_0p5Hz_interp_Pa"].isna(), "run"]))
    if shown["temperature_K"].isna().any():
        raise ValueError("Runs without temperature: " + ", ".join(shown.loc[shown["temperature_K"].isna(), "run"]))
    T_axis = float(shown["temperature_K"].mean())
    shown["xi_rheo_nm"] = np.asarray(calculate_network_mesh_size(shown["Gp_rep_Pa"], shown["temperature_K"], 1.0))

    mp = data["mesh_pooled"]
    pool_T = float(data["mesh_size_table"].query("level == 'specimen'")["temperature_K"].mean())
    gp_ref = BOLTZMANN_CONSTANT * pool_T / (mp["mean"] * 1e-9) ** 3
    gp_ref_lo = BOLTZMANN_CONSTANT * pool_T / (mp["ci_high"] * 1e-9) ** 3
    gp_ref_hi = BOLTZMANN_CONSTANT * pool_T / (mp["ci_low"] * 1e-9) ** 3

    def g_to_xi(g):
        g = np.asarray(g, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(g > 0, (BOLTZMANN_CONSTANT * T_axis / np.abs(g)) ** (1 / 3) * 1e9, np.inf)

    def xi_to_g(x):
        x = np.asarray(x, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, BOLTZMANN_CONSTANT * T_axis / (np.abs(x) * 1e-9) ** 3, np.inf)

    out = C.folder("rheo")
    w = C.WIDTH_IN[WIDTH]
    with C.style():
        fig, ax = plt.subplots(figsize=(w, w / C.RATIO))
        ax.axhspan(gp_ref_lo, gp_ref_hi, color=COLOR_REF, alpha=0.12, lw=0, zorder=1)
        ax.axhline(gp_ref, color=COLOR_REF, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.plot(shown["age_d"], shown["Gp_rep_Pa"], "o", mfc=COLOR_GP[0], mec=COLOR_GP[1], alpha=POINT_ALPHA, zorder=3)
        ax.plot(shown["age_d"], shown["Gpp_0p5Hz_interp_Pa"], "s", mfc="white", mec=COLOR_GPP[1], zorder=3)
        ax.set_yscale("log")
        ax.set_xlim(0, 22)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
        ax.yaxis.set_minor_locator(mticker.LogLocator(subs=np.arange(2, 10), numticks=100))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(20, 3000)
        ax.set_xlabel(r"Gel age $t$ (d)")
        ax.set_ylabel(r"Modulus $G'$, $G''$ at 0.5 Hz (Pa)")
        ax.tick_params(axis="y", which="both", right=False)
        sec = ax.secondary_yaxis("right", functions=(g_to_xi, xi_to_g))
        sec.yaxis.set_major_locator(mticker.FixedLocator(XI_TICKS_NM))
        sec.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        sec.yaxis.set_minor_locator(mticker.NullLocator())
        sec.tick_params(which="both", direction="in")
        sec.set_ylabel(r"Mesh size $\xi_\mathrm{rheo}$ from $G'$ (nm)")
        ax.legend(handles=[
            Line2D([], [], marker="o", ls="none", mfc=COLOR_GP[0], mec=COLOR_GP[1], label=r"Storage modulus $G'$"),
            Line2D([], [], marker="s", ls="none", mfc="white", mec=COLOR_GPP[1], label=r"Loss modulus $G''$"),
            Line2D([], [], color=COLOR_REF, lw=1.0, ls=(0, (4, 3)),
                   label=rf"$G'$ = {gp_ref:.0f} Pa for $\xi$ = {mp['mean']:.1f} nm (< 10 d, 95 % CI)"),
        ], loc="upper center", bbox_to_anchor=(0.5, 0.66))   # free band between the G' and G'' points
        C.save_plot(fig, out / STEM)
        plt.close(fig)

    cols = ["run", "file", "age_d", "specimen_id", "cast", "qc_status", "qc_codes", "Gp_rep_Pa", "Gp_rep_source",
            "Gpp_0p5Hz_interp_Pa", "tan_delta_0p5Hz_interp", "temperature_K", "xi_rheo_nm"]
    table = shown[cols].sort_values(["age_d", "run"]).reset_index(drop=True)
    C.write_data(table, out / f"{STEM}_daten", "Rheology: G', G'' at 0.5 Hz and xi_rheo of every qc_filtered run",
                 notes=(f"xi_rheo = (k_B T / G')^(1/3) per run at its own temperature. Reference line: pooled mesh size "
                        f"{mp['mean']:.2f} nm (95 % CI {mp['ci_low']:.2f}-{mp['ci_high']:.2f} nm, N = {mp['N']} "
                        f"specimens < 10 d) -> G' = {gp_ref:.1f} Pa (band {gp_ref_lo:.1f}-{gp_ref_hi:.1f} Pa) at "
                        f"T = {pool_T:.3f} K. Source: {data['source']}.",))
    excl = [dict(file=r.file, step=f"run selection {data['selection']} (E008, E025)",
                 parameter="QC status FAIL or codes axial_force, presheared, cracks, group_outlier", n_before=1,
                 n_after=0, reason=f"{r.run} ({r.age_d:g} d): {r.qc_status}: {r.qc_codes}")
            for r in fs.itertuples() if not (r.in_statistics and np.isfinite(r.Gp_rep_Pa))]
    C.write_exclusions(excl, out / f"{STEM}_exclusions", "Rheology figure: frequency sweeps not shown")
    per_age = table.groupby("age_d").agg(n_runs=("run", "size"), Gp_min=("Gp_rep_Pa", "min"),
                                         Gp_max=("Gp_rep_Pa", "max"), Gpp_min=("Gpp_0p5Hz_interp_Pa", "min"),
                                         Gpp_max=("Gpp_0p5Hz_interp_Pa", "max"), xi_min=("xi_rheo_nm", "min"),
                                         xi_max=("xi_rheo_nm", "max")).reset_index()
    C.sidecar(out / STEM, {
        "source": str(C.PKL["rheo"]), "selection": data["selection"], "n_runs_shown": len(table),
        "n_runs_not_shown": len(excl), "axis_temperature_K": T_axis,
        "reference": {"xi_pooled_nm": mp["mean"], "xi_ci95": [mp["ci_low"], mp["ci_high"]], "N_specimens": mp["N"],
                      "temperature_K": pool_T, "Gp_Pa": gp_ref, "Gp_band_Pa": [gp_ref_lo, gp_ref_hi]},
        "per_age": per_age.to_dict("records"),
    })
    print(f"Rheology figure: {len(table)} runs shown, {len(excl)} not shown; reference G' = {gp_ref:.1f} Pa "
          f"for xi = {mp['mean']:.2f} nm")
    print(per_age.to_string(index=False, float_format=lambda v: f"{v:.1f}"))


if __name__ == "__main__":
    main()
