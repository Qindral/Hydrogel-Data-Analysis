"""
Lattice schematic and pore sizes (cavity and throat) of the phantom network with junction
functionality f = 3 for the 20 mg/mL hydrogel, as a supplement to the f = 4, 6, 8 panels
of rheo_hyd20_key_figures.py (figure 3a, tables 3a-3d). That script is not changed and
none of its outputs are overwritten.
Consumer stage: reads only cache/rheo_hyd20_results.pkl written by Rheo_Hyd20_Compute.py
(run that first); raw .tri files are never touched and nothing is refitted here.

Lattice for f = 3: srs net (Laves graph, "K4 crystal", Wells (10,3)-a), space group I4_132;
8 junctions and 12 strands per cubic cell, junctions at the Wyckoff 8a positions generated
from (1/8, 1/8, 1/8), strand length b = sqrt(2) a / 4, all angles 120 deg, every junction
planar. It is the only 3-connected net with cubic symmetry in which all junctions and all
strands are equivalent. srs is the RCSR symbol (SrSi2: the Si substructure of strontium
disilicide). Chosen by the user, 2026-12-10 (ENTSCHEIDUNGEN.md E077 A); the strands come
from rheo_hyd20_key_figures.lattice_segments(3), which since then also carries f = 3 in its
tables and in fig3b.

Everything else follows rheo_hyd20_key_figures.py unchanged (decisions E008, E025-E028):
  - G' at 0.5 Hz (Gp_rep_Pa) of the qc_filtered specimens younger than 10 d (pooled);
  - phantom network nu = G' / ((1 - 2/f) k_B T), front factor 1/3 for f = 3;
    xi_f = nu^(-1/3), cell edge a = 12^(1/3) xi_f;
  - cavity diameter = kappa_cav a - d_f, throat diameter = kappa_thr a - d_f, kappa_cav the
    exact maximum of the distance to the strand axes, kappa_thr the exact minimum of that
    distance on the straight line between neighbouring cavity centres (same algorithm as
    lattice_pore_geometry() there, here with the srs strands as input); the grid percolation
    of network_geometry.py is a lower bound of the throat and only a check;
  - per specimen d_f = 9, 11, 13 nm; pooled mean with 95 % t CI over specimens; at
    d_f = 11 nm the CI combined in quadrature with 1.96 x 4 nm / sqrt(12) (d_f uniform 9-13 nm);
  - rendering with render_lattice() of rheo_hyd20_key_figures.py (same scale, view direction,
    strand tubes, cavity sphere, throat ring and cavity circumference as the f = 4, 6, 8 panels).

Writes to OUTPUT_DIR (the Rheology folder of the dissertation results):
  fig3a_lattice_cells_f3.png         rendering f = 3 (same settings as fig3a_lattice_cells_f<f>.png)
  fig3a_lattice_cell_f3.pdf          the rendering as one panel (width class third), 10 nm bar,
                                     a, cavity and throat at d_f = 11 nm below the image
  table3_f3_pore_geometry_factors.csv
  table3_f3_pore_size.csv            xi_f, a, b, cavity, throat per d_f (mean, SD, 95 % CI)
  table3_f3_pore_size_per_specimen.csv
  table3_f3_pore_size_combined.csv   cavity and throat at d_f = 11 nm with combined uncertainty
  verification_f3_synthetic.csv      checks against known answers (run before the data)
  rheo_hyd20_lattice_f3_exclusions.csv
  rheo_hyd20_lattice_f3.xlsx         all tables above as sheets
No downstream consumer.
"""
from __future__ import annotations

import pickle
from itertools import combinations
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

from hydro_analysis.core.physics import BOLTZMANN_CONSTANT, calculate_network_mesh_size
from hydro_analysis.Rheology import network_geometry as ng
from hydro_analysis.Rheology import rheo_hyd20_key_figures as kf

# ── Configuration ──────────────────────────────────────────────────────────────
CACHE_PATH = kf.CACHE_PATH
STYLE_PATH = kf.STYLE_PATH
OUTPUT_DIR = kf.OUTPUT_DIR
SELECTION = kf.SELECTION                  # decided by user, 2026-10-08 (E008, E025)
POOL_MAX_AGE_D = kf.POOL_MAX_AGE_D        # decided by user, 2026-10-08 (E025)
STRAND_DIAMETER_RANGE_NM = kf.STRAND_DIAMETER_RANGE_NM          # decided by user, 2026-10-08
STRAND_DIAMETERS_TABLE_NM = kf.STRAND_DIAMETERS_TABLE_NM        # set by Claude (as in key figures)
STRAND_DIAMETER_DRAWING_NM = kf.STRAND_DIAMETER_DRAWING_NM      # set by Claude (as in key figures)
STRAND_DIAMETER_COVERAGE = kf.STRAND_DIAMETER_COVERAGE          # decided by user, 2026-10-08 (E027)
FUNCTIONALITY = 3                         # requested by user, 2026-12-10
LATTICE = kf.LATTICE_NAME[FUNCTIONALITY]  # srs, decided by user, 2026-12-10 (E077 A)
SRS_SEED_SITE = kf.SRS_SEED_SITE           # Wyckoff 8a of I4_132, decided by user, 2026-12-10 (E077 A)
STRANDS_PER_CELL = kf.STRANDS_PER_CELL[FUNCTIONALITY]
STRAND_LENGTH_PER_EDGE = kf.STRAND_LENGTH_PER_EDGE[FUNCTIONALITY]
COLOR = kf.COLOR_F[FUNCTIONALITY]          # style guide §11, special marking C (base, dark); set by Claude
VERIFY_GRID_POINTS = (48, 96)             # grid percolation check of the throat (lower bound)
PANEL_HEIGHT_IN = 2.45                    # same panel height as fig3a_lattice_cells.pdf; set by Claude


# ── Lattice geometry ───────────────────────────────────────────────────────────

def pore_geometry(segments: np.ndarray, n: int = 48) -> Dict[str, object]:
    """Same algorithm as kf.lattice_pore_geometry(), with the strand axes as argument."""
    field = ng.axis_distance_field(segments, n)
    candidates = np.argwhere(field >= field.max() - 1e-9) / n
    refined = []
    for c in candidates:
        res = optimize.minimize(lambda p: -kf.axis_distance(segments, p)[0], c, method="Nelder-Mead",
                                options={"xatol": 1e-10, "fatol": 1e-12})
        refined.append((res.x % 1.0, -res.fun))
    r_cav = max(r for _, r in refined)
    centres = np.array([c for c, r in refined if r >= r_cav - 1e-8])
    # Merge duplicates found from neighbouring grid points.
    unique = []
    for c in centres:
        if not any(np.linalg.norm((c - u + 0.5) % 1.0 - 0.5) < 1e-5 for u in unique):
            unique.append(c)
    centres = np.array(unique)
    centre = centres[np.argmin(np.linalg.norm(centres - 0.5, axis=1))]

    images = np.concatenate([centres + s for s in kf._SHIFTS])
    dist = np.linalg.norm(images - centre, axis=1)
    nearest = dist[dist > 1e-6].min()
    neighbours = images[(dist > 1e-6) & (dist < nearest * 1.001)]
    best = (-np.inf, None, None)
    for q in neighbours:
        res = optimize.minimize_scalar(lambda t: kf.axis_distance(segments, centre + t * (q - centre))[0],
                                       bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-10})
        coarse = kf.axis_distance(segments, centre + np.linspace(0, 1, 2001)[:, None] * (q - centre)).min()
        r = min(res.fun, coarse)
        mid = centre + res.x * (q - centre)
        if r > best[0] + 1e-9 or (abs(r - best[0]) <= 1e-9 and np.linalg.norm(mid - 0.5) < np.linalg.norm(best[1] - 0.5)):
            best = (r, mid, (q - centre) / np.linalg.norm(q - centre))
    return {
        "segments": segments,
        "cavity_axis_diameter": 2.0 * r_cav,
        "throat_axis_diameter": 2.0 * best[0],
        "cavity_centre": centre,
        "throat_centre": best[1],
        "throat_normal": best[2],
        "cavity_centres_per_cell": len(centres),
        "cavity_neighbours": len(neighbours),
        "cavity_neighbour_distance": nearest,
    }


def cell_edge_nm(storage_modulus_Pa, temperature_K):
    xi = calculate_network_mesh_size(storage_modulus_Pa, temperature_K, 1.0 - 2.0 / FUNCTIONALITY)
    return STRANDS_PER_CELL ** (1.0 / 3.0) * xi


# ── Verification on known answers ──────────────────────────────────────────────

def verify_on_synthetic(geo: dict) -> pd.DataFrame:
    """Checks with known answers; raises if one fails. Run before any real data are used."""
    rows = []

    def check(name: str, recovered: float, true: float, tol: float) -> None:
        rows.append({"check": name, "true": true, "recovered": recovered, "abs_error": recovered - true,
                     "tolerance": tol, "passed": bool(abs(recovered - true) <= tol)})

    # 1) srs topology: 8 junctions, 12 strands, 3 strands per junction, length sqrt(2)/4, angles 120 deg, planar.
    seg = geo["segments"]
    sites = kf._i4132_orbit(SRS_SEED_SITE)
    check("srs junctions per cell", len(sites), 8, 0)
    check("srs strands per cell", len(seg), STRANDS_PER_CELL, 0)
    lengths = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    check("srs strand length / a, max deviation", float(np.abs(lengths - STRAND_LENGTH_PER_EDGE).max()), 0.0, 1e-9)
    ends = np.concatenate([seg[:, 0], seg[:, 1]]) % 1.0
    for i, p in enumerate(sites):
        bonds = [s[1] - s[0] if np.allclose(s[0] % 1.0, p) else s[0] - s[1]
                 for s in seg if np.allclose(s[0] % 1.0, p) or np.allclose(s[1] % 1.0, p)]
        check(f"srs junction {i}: strands", len(bonds), 3, 0)
        angles = [np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))) for u, v in combinations(bonds, 2)]
        check(f"srs junction {i}: max |angle - 120 deg|", float(np.abs(np.array(angles) - 120.0).max()), 0.0, 1e-6)
        check(f"srs junction {i}: planarity |det|", float(abs(np.linalg.det(np.array(bonds)))), 0.0, 1e-12)
    gap = np.linalg.norm((ends[:, None] - sites[None] + 0.5) % 1.0 - 0.5, axis=2).min(axis=1)
    check("srs strand ends lie on junctions, max distance", float(gap.max()), 0.0, 1e-9)

    # 2) The pore algorithm with the strands as input reproduces the analytic simple cubic, diamond and bcc values.
    analytic = {6: (np.sqrt(2.0), 1.0), 4: (np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(2.0)), 8: (np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(2.0))}
    for f, (cav, thr) in analytic.items():
        g = pore_geometry(kf.lattice_segments(f))
        check(f"cavity axis diameter / a, {kf.LATTICE_NAME[f]} (analytic)", g["cavity_axis_diameter"], cav, 1e-6)
        check(f"throat axis diameter / a, {kf.LATTICE_NAME[f]} (analytic)", g["throat_axis_diameter"], thr, 1e-6)

    # 3) Grid percolation is a lower bound of the srs throat and converges to it.
    previous = 0.0
    for n in VERIFY_GRID_POINTS:
        grid_thr = 2.0 * ng.throat_axis_radius(ng.axis_distance_field(seg, n))
        exact = geo["throat_axis_diameter"]
        rows.append({"check": f"grid percolation throat / a, srs, n = {n}", "true": exact, "recovered": grid_thr,
                     "abs_error": grid_thr - exact, "tolerance": np.nan,
                     "passed": bool(grid_thr <= exact + 2e-4 and grid_thr >= previous - 2e-4)})
        previous = grid_thr
    # Grid maximum of the distance field is a lower bound of the exact cavity.
    grid_cav = 2.0 * float(ng.axis_distance_field(seg, VERIFY_GRID_POINTS[-1]).max())
    rows.append({"check": f"grid cavity / a, srs, n = {VERIFY_GRID_POINTS[-1]}", "true": geo["cavity_axis_diameter"],
                 "recovered": grid_cav, "abs_error": grid_cav - geo["cavity_axis_diameter"], "tolerance": np.nan,
                 "passed": bool(grid_cav <= geo["cavity_axis_diameter"] + 1e-9)})

    # 4) Round trip: G' of a synthetic srs lattice with known cell edge, recovered cell edge.
    temperature, a_true_nm = 298.15, 30.0
    nu = STRANDS_PER_CELL / (a_true_nm * 1e-9) ** 3
    g_prime = (1.0 - 2.0 / FUNCTIONALITY) * nu * BOLTZMANN_CONSTANT * temperature
    check("cell edge from G' (nm), f = 3", float(cell_edge_nm(g_prime, temperature)), a_true_nm, 1e-9)

    table = pd.DataFrame(rows)
    if not table["passed"].all():
        raise RuntimeError("Verification failed:\n" + table[~table["passed"]].to_string(index=False))
    return table


# ── Tables ─────────────────────────────────────────────────────────────────────

def pore_tables(pool: pd.DataFrame, geo: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Geometric factors, pooled pore sizes, per-specimen values and the combined table at d_f = 11 nm."""
    edge = STRANDS_PER_CELL ** (1.0 / 3.0)
    factors = pd.DataFrame([{
        "f": FUNCTIONALITY, "lattice": LATTICE, "front factor 1 - 2/f": 1.0 - 2.0 / FUNCTIONALITY,
        "strands per cell": STRANDS_PER_CELL, "a / xi_f": edge, "b / a": STRAND_LENGTH_PER_EDGE,
        "cavity axis diameter / a": geo["cavity_axis_diameter"], "throat axis diameter / a": geo["throat_axis_diameter"],
        "cavity axis diameter / xi_f": geo["cavity_axis_diameter"] * edge,
        "throat axis diameter / xi_f": geo["throat_axis_diameter"] * edge,
        "cavity centres per cell": geo["cavity_centres_per_cell"],
        "neighbouring cavities": geo["cavity_neighbours"],
        "cavity-cavity distance / a": geo["cavity_neighbour_distance"],
        "relation": "d_cavity = (cavity/xi_f) xi_f - d_f;  d_throat = (throat/xi_f) xi_f - d_f",
    }])
    xi = np.asarray(calculate_network_mesh_size(pool["Gp_rep_Pa"], pool["temperature_K"], 1.0 - 2.0 / FUNCTIONALITY))
    a = edge * xi
    frames = []
    for d_f in STRAND_DIAMETERS_TABLE_NM:
        frame = pool[["specimen_id", "cast", "age_d", "runs", "Gp_rep_Pa", "temperature_K"]].copy()
        frame["xi_affine_nm"] = np.asarray(calculate_network_mesh_size(pool["Gp_rep_Pa"], pool["temperature_K"], 1.0))
        frame["f"], frame["lattice"], frame["d_f_nm"] = FUNCTIONALITY, LATTICE, d_f
        frame["xi_f_nm"], frame["a_nm"], frame["b_nm"] = xi, a, a * STRAND_LENGTH_PER_EDGE
        for kind in ("cavity", "throat"):
            d = a * geo[f"{kind}_axis_diameter"] - d_f
            frame[f"{kind}_nm"] = np.where(d > 0, d, np.nan)
        frames.append(frame)
    per_spec = pd.concat(frames, ignore_index=True)

    rows = []
    for d_f, g in per_spec.groupby("d_f_nm"):
        row = {"f": FUNCTIONALITY, "lattice": LATTICE, "d_f (nm)": d_f, "N specimens": len(g),
               "ages (d)": ", ".join(f"{x:g}" for x in sorted(g["age_d"].unique()))}
        for col, name in (("Gp_rep_Pa", "G' at 0.5 Hz (Pa)"), ("xi_affine_nm", "xi affine (nm)"), ("xi_f_nm", "xi_f (nm)"),
                          ("a_nm", "cell edge a (nm)"), ("b_nm", "strand length b (nm)"),
                          ("cavity_nm", "cavity diameter (nm)"), ("throat_nm", "throat diameter (nm)")):
            s = kf.ci_t(g[col].tolist())
            row.update({f"{name} mean": s["mean"], f"{name} SD": s["sd"], f"{name} 95 % CI half-width": s["ci_half"]})
            if col in ("cavity_nm", "throat_nm"):
                row[f"{name} N valid"] = s["N"]
        rows.append(row)

    width = STRAND_DIAMETER_RANGE_NM[1] - STRAND_DIAMETER_RANGE_NM[0]
    u_df = STRAND_DIAMETER_COVERAGE * width / np.sqrt(12.0)
    g = per_spec[per_spec["d_f_nm"] == STRAND_DIAMETER_DRAWING_NM]
    comb = {"f": FUNCTIONALITY, "lattice": LATTICE, "d_f (nm)": STRAND_DIAMETER_DRAWING_NM, "N specimens": len(g),
            "cell edge a (nm)": g["a_nm"].mean(), "d_f contribution (nm)": u_df,
            "d_f contribution definition": f"{STRAND_DIAMETER_COVERAGE} x ({width:g} nm / sqrt(12)), uniform "
                                           f"{STRAND_DIAMETER_RANGE_NM[0]:g}-{STRAND_DIAMETER_RANGE_NM[1]:g} nm"}
    for kind in ("cavity", "throat"):
        s = kf.ci_t(g[f"{kind}_nm"].tolist())
        comb.update({f"{kind} diameter (nm)": s["mean"], f"{kind} 95 % CI half-width (nm)": s["ci_half"],
                     f"{kind} combined 95 % uncertainty (nm)": float(np.hypot(s["ci_half"], u_df))})
    return factors, pd.DataFrame(rows), per_spec, pd.DataFrame([comb])


# ── Figure ─────────────────────────────────────────────────────────────────────

def plot_cell(geo: dict, combined: pd.DataFrame, png: Path, path: Path) -> None:
    """One panel like those of fig3a_lattice_cells.pdf, with a, cavity and throat (d_f = 11 nm) below."""
    c = combined.iloc[0]
    a = float(c["cell edge a (nm)"])
    px_per_nm = kf.render_lattice(geo, a, COLOR, png)
    # Explicit axes position instead of the constrained layout of thesis.mplstyle.
    fig = plt.figure(figsize=(kf.WIDTH_IN["third"], PANEL_HEIGHT_IN), layout="none")
    ax = fig.add_axes((0.0, 0.22, 1.0, 0.68))
    ax.imshow(plt.imread(png), interpolation="lanczos")
    x0, y0 = 0.04 * kf.RENDER_PX, 0.985 * kf.RENDER_PX
    ax.plot([x0, x0 + kf.RENDER_SCALE_BAR_NM * px_per_nm], [y0, y0], color="black", lw=1.5, solid_capstyle="butt")
    ax.text(x0 + 0.5 * kf.RENDER_SCALE_BAR_NM * px_per_nm, y0 - 0.015 * kf.RENDER_PX, f"{kf.RENDER_SCALE_BAR_NM:g} nm",
            ha="center", va="bottom", fontsize=8)
    ax.set_axis_off()
    fig.text(0.5, 0.985, f"f = {FUNCTIONALITY}, srs", ha="center", va="top", fontsize=9)
    lines = (f"a = {a:.1f} nm",
             f"cavity {c['cavity diameter (nm)']:.1f} ± {c['cavity combined 95 % uncertainty (nm)']:.1f} nm",
             f"throat {c['throat diameter (nm)']:.1f} ± {c['throat combined 95 % uncertainty (nm)']:.1f} nm")
    for i, line in enumerate(lines):
        fig.text(0.5, 0.205 - 0.062 * i, line, ha="center", va="top", fontsize=8)
    fig.savefig(path, format="pdf", dpi=600)
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"{CACHE_PATH} not found; run Rheo_Hyd20_Compute.py first.")

    geo = pore_geometry(kf.lattice_segments(FUNCTIONALITY))
    verification = verify_on_synthetic(geo)
    print("Verification on known answers (all passed):")
    print(verification[["check", "true", "recovered"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    with open(CACHE_PATH, "rb") as fh:
        cache = pickle.load(fh)
    if cache["config"]["stats_exclude_qc_codes"] != ("axial_force", "presheared", "cracks", "group_outlier"):
        raise ValueError(f"Cache uses QC codes {cache['config']['stats_exclude_qc_codes']}, not the ones decided in E025.")
    specimens = cache["tables"]["stability_specimen_level"]
    specimens = specimens[specimens["selection"] == SELECTION]
    fs_spec = specimens[specimens["sweep_type"] == "frequency_sweep"].dropna(subset=["Gp_rep_Pa"])
    pool = fs_spec[fs_spec["age_d"] < POOL_MAX_AGE_D]
    if pool["temperature_K"].isna().any():
        raise ValueError(f"Missing temperature for {list(pool.loc[pool['temperature_K'].isna(), 'specimen_id'])}")

    factors, pores, per_spec, combined = pore_tables(pool, geo)
    runs = kf.run_table(cache, [])
    exclusions = kf.exclusion_log(cache, runs)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with plt.style.context(str(STYLE_PATH)):
        plot_cell(geo, combined, OUTPUT_DIR / "fig3a_lattice_cells_f3.png", OUTPUT_DIR / "fig3a_lattice_cell_f3.pdf")

    tables = {
        "table3_f3_pore_geometry_factors": factors,
        "table3_f3_pore_size": pores,
        "table3_f3_pore_size_per_specimen": per_spec,
        "table3_f3_pore_size_combined": combined,
        "verification_f3_synthetic": verification,
        "rheo_hyd20_lattice_f3_exclusions": exclusions,
    }
    for name, table in tables.items():
        table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    with pd.ExcelWriter(OUTPUT_DIR / "rheo_hyd20_lattice_f3.xlsx") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)

    r_cav = geo["cavity_axis_diameter"] / 2
    r_thr = geo["throat_axis_diameter"] / 2
    shift = np.sqrt(r_cav ** 2 - r_thr ** 2) - np.linalg.norm(geo["throat_centre"] - geo["cavity_centre"])
    print(f"\nsrs: cavity axis diameter {geo['cavity_axis_diameter']:.6f} a, throat axis diameter "
          f"{geo['throat_axis_diameter']:.6f} a, {geo['cavity_centres_per_cell']} cavities per cell, "
          f"{geo['cavity_neighbours']} neighbours at {geo['cavity_neighbour_distance']:.6f} a; "
          f"throat ring shifted onto the sphere by {shift:+.4f} a (drawing only)")
    print(f"Specimens (qc_filtered, < {POOL_MAX_AGE_D} d): {len(pool)}: "
          + ", ".join(f"{s} ({a:g} d, {g:.0f} Pa)" for s, a, g in pool[["specimen_id", "age_d", "Gp_rep_Pa"]].to_numpy()))
    print("\nPore sizes f = 3:")
    print(pores[["d_f (nm)", "N specimens", "xi_f (nm) mean", "cell edge a (nm) mean", "cavity diameter (nm) mean",
                 "cavity diameter (nm) 95 % CI half-width", "throat diameter (nm) mean",
                 "throat diameter (nm) 95 % CI half-width"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("\nCombined at d_f = 11 nm:")
    print(combined.drop(columns=["d_f contribution definition"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nOutput: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
