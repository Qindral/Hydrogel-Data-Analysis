"""
Shared helpers of hydro_analysis/grafiken_data (user, 2026-12-07: one folder of scripts, one script per figure,
data pickled together, figures in the style of the "Refined" figures, everything saved below SAVE_ROOT).
No analysis here: output folders and saving rules.

Saving rules (Styleguide_Figures_Dissertation.md section 3; user 2026-12-10: "Speichere immer nur Tabellen als CSV
ab, nicht als PDF und nur Abbildungen als PDF", replaces the table PDFs of 2026-12-07):
  plots                      -> <name>.pdf (vector, fixed size, never bbox_inches="tight"); PDF only for figures
  microscopy images          -> <name>.png, 600 dpi (style guide section 3)
  every data table           -> <name>.csv only (UTF-8 with BOM, opens in Excel); title and notes of the table in
                                tabellen_hinweise.json of the same folder (one entry per CSV)
  data of every plot         -> <name>_plotdaten*.csv (user 2026-12-09)
  parameters and numbers     -> <name>.json sidecar
  exclusions                 -> <name>_exclusions.csv, columns file, step, parameter, n_before, n_after, reason
Pickled data (written by daten_pickeln.py, read by the figure scripts) go to SAVE_ROOT/00_Daten_pkl.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Configuration ──────────────────────────────────────────────────────────────
SAVE_ROOT = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder"
                 r"\Experiments and Results - Data\Grafiken_Data")          # decided by user, 2026-12-07
FOLDERS = {                                                                # numbering continues 01-04 of the simulation repo
    "pkl": SAVE_ROOT / "00_Daten_pkl",
    "frap": SAVE_ROOT / "05_FRAP",
    "interaction": SAVE_ROOT / "06_Partikel_Gel_Wechselwirkung",
    "rheo": SAVE_ROOT / "07_Rheologie",
    "amsden": SAVE_ROOT / "08_Amsden_SPT_FRAP",
    "spt_traj": SAVE_ROOT / "09_SPT_Trajektorien",          # folders 09-15: SPT figures, user 2026-12-09
    "spt_imsd": SAVE_ROOT / "10_SPT_iMSD",
    "spt_films": SAVE_ROOT / "11_SPT_Filmvarianz",
    "spt_hist": SAVE_ROOT / "12_SPT_Verteilungen_D_n",
    "spt_emsd": SAVE_ROOT / "13_SPT_Ensemble_MSD",
    "spt_locerr": SAVE_ROOT / "14_SPT_Lokalisierungsfehler",
    "spt_size": SAVE_ROOT / "15_SPT_Groessenabhaengigkeit",
    "spt_anomal": SAVE_ROOT / "16_SPT_Anomaler_Exponent",   # user, 2026-12-10
}
PKL = {
    "frap": FOLDERS["pkl"] / "frap_daten.pkl",
    "rheo": FOLDERS["pkl"] / "rheologie_daten.pkl",
    "fluidfm": FOLDERS["pkl"] / "fluidfm_daten.pkl",
    "zeta5": FOLDERS["pkl"] / "zeta_5um_daten.pkl",
    "spt_amsden": FOLDERS["pkl"] / "spt_amsden_daten.pkl",
    "spt": FOLDERS["pkl"] / "spt_daten.pkl",
    # raw imports (rohdaten_einlesen.py, user 2026-12-09): the only reads of raw files, input of daten_pickeln.py
    "roh_frap": FOLDERS["pkl"] / "roh" / "frap_bildserie_roh.pkl",
    "roh_fluidfm": FOLDERS["pkl"] / "roh" / "fluidfm_roh.pkl",
    "roh_zeta5": FOLDERS["pkl"] / "roh" / "zeta_5um_roh.pkl",
    "roh_spt": FOLDERS["pkl"] / "roh" / "spt_bilder_roh.pkl",
}
STYLE_PATH = Path(__file__).resolve().parents[1] / "thesis.mplstyle"
WIDTH_IN = {"full": 6.30, "narrow": 4.72, "half": 3.07, "third": 2.01}     # style guide section 2
RATIO = 1.42
ERR_KW = dict(elinewidth=0.8, capsize=2.0, capthick=0.8)                   # style guide section 7
EXCLUSION_COLUMNS = ["file", "step", "parameter", "n_before", "n_after", "reason"]


def folder(key: str) -> Path:
    path = FOLDERS[key]
    path.mkdir(parents=True, exist_ok=True)
    return path


def style():
    return plt.style.context(str(STYLE_PATH))


def save_plot(fig, path) -> Path:
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    print(f"  figure {path}")
    return path


def save_image(fig, path) -> Path:
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=600)
    print(f"  image  {path}")
    return path


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, datetime, pd.Timestamp)):
        return str(o)
    raise TypeError(type(o))


def sidecar(path, data: dict) -> Path:
    path = Path(path).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"created": f"{datetime.now():%Y-%m-%d %H:%M}", **data}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return path


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        a = abs(v)
        return f"{v:.3e}" if a != 0 and (a >= 1e5 or a < 1e-3) else f"{v:.4g}"
    return "" if v is None else str(v)


def write_data(df: pd.DataFrame, path, title: str, notes=()) -> Path:
    """Data table as CSV (user, 2026-12-10: tables only as CSV); title and notes go to tabellen_hinweise.json of the
    folder, keyed by the CSV file name."""
    path = Path(path).with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    index = path.parent / "tabellen_hinweise.json"
    entries = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
    entries[path.name] = {"title": title, "notes": list(notes), "rows": len(df), "written": f"{datetime.now():%Y-%m-%d %H:%M}"}
    index.write_text(json.dumps(dict(sorted(entries.items())), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  data   {path}")
    return path


def write_csv(df: pd.DataFrame, path) -> Path:
    """Plot data as CSV (user, 2026-12-09: the data of every plot as csv), without an entry in tabellen_hinweise.json."""
    path = Path(path).with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  csv    {path} ({len(df)} rows)")
    return path


def write_exclusions(rows: list[dict], path, title: str) -> Path:
    """Exclusion log (rule 0.1.3); written even when empty so that its absence is never ambiguous."""
    df = pd.DataFrame(rows, columns=EXCLUSION_COLUMNS)
    return write_data(df, path, title, notes=("One row per file or measurement that is not shown or not used, "
                                              "with the step and the reason.",))


def load_pkl(key: str) -> dict:
    import pickle
    path = PKL[key]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run hydro_analysis/grafiken_data/daten_pickeln.py first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)
