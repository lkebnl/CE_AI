"""
CE_AI_batch.py  -  Batch QC analysis runner for all report_FEMB*.csv files

Discovers every *_QC/**/report_FEMB*.csv under the project root, runs the
full step_01 -> step_021 (PDF) + step_022 (boxplot) pipeline on each board,
then generates a fleet-wide combined view.

Output layout
-------------
CE_AI_results/
  {FEMB_ID}_{DD}_{HHMMSS}/       <- one folder per board x test session
      step1_parsed.csv
      GroupA_report.pdf
      GroupB_report.pdf
      boxplot_GroupA.png
      boxplot_GroupB.png
  combined/                       <- all boards pooled
      all_boards_merged.csv
      combined_boxplot_GroupA.png
      combined_boxplot_GroupB.png
"""

import re
import sys
import os
from pathlib import Path

# Must set backend BEFORE any matplotlib import (step_022 pulls in pyplot)
import matplotlib
matplotlib.use("Agg")

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = Path(__file__).parent          # C:\Users\lke\Desktop\CE_AI
RESULTS_DIR = BASE_DIR / "CE_AI_results"

# ---------------------------------------------------------------------------
# Import sibling analysis modules
# ---------------------------------------------------------------------------
sys.path.insert(0, str(BASE_DIR))

from CE_AI_step_01 import parse_bandgap_rms_step1

# PDF report (requires reportlab); degrade gracefully if absent
try:
    from CE_AI_step_021 import build_pdf, assign_group
    HAS_PDF = True
except ImportError as _e:
    print(f"[WARN] PDF reports disabled (reportlab missing?): {_e}")
    HAS_PDF = False

from CE_AI_step_022 import plot_group

# If PDF module didn't load, borrow assign_group from step_022
if not HAS_PDF:
    from CE_AI_step_022 import assign_group   # noqa: F811  (same logic)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def extract_test_time(qc_folder: str) -> str:
    """
    Pull DD_HHMMSS from folder names like:
        06_17_41_30_CTS_BNL_..._RT_QC
    Returns e.g. '06_174130'.  Falls back to the first 10 chars.
    """
    m = re.match(r"^(\d{2})_(\d{2})_(\d{2})_(\d{2})_", qc_folder)
    if m:
        dd, hh, mm, ss = m.groups()
        return f"{dd}_{hh}{mm}{ss}"
    return qc_folder[:10]


def fs_safe(name: str) -> str:
    """Replace filesystem-unfriendly characters with underscores."""
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name)


def read_board_id(csv_path: Path) -> str:
    """
    Lightweight scan: read only until the SLOT*_FEMBID line (line ~7).
    Avoids loading the entire 250 KB CSV just to get the board name.
    """
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("SLOT") and "FEMBID" in line:
                    parts = line.split(",", 1)
                    if len(parts) == 2:
                        return parts[1].strip()
    except Exception:
        pass
    return csv_path.stem   # fallback: filename without extension


def prep_df(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce channel column to int and add the group (A/B) column."""
    df = df.copy()
    df["channel"] = pd.to_numeric(df["channel"], errors="coerce")
    df = df.dropna(subset=["channel"])
    df["channel"] = df["channel"].astype(int)
    df["group"]   = df["channel"].apply(assign_group)
    return df


def get_configs(df: pd.DataFrame) -> list:
    """Return all QC_05_xx_Bandgap_RMS__ columns present in df."""
    return [c for c in df.columns
            if str(c).startswith("QC_05_") and "Bandgap_RMS" in str(c)]


# ---------------------------------------------------------------------------
# Per-board-session processing
# ---------------------------------------------------------------------------

def process_one(csv_path: Path, out_dir: Path) -> "pd.DataFrame | None":
    """
    Parse one report_FEMB*.csv, run step_021 PDF + step_022 boxplot,
    save all outputs under out_dir.
    Returns the parsed (prepped) DataFrame on success, None on failure.
    """
    try:
        df_raw = parse_bandgap_rms_step1(str(csv_path))
    except Exception as exc:
        print(f"    [SKIP] parse failed: {exc}")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- step1 CSV --------------------------------------------------------
    df_raw.to_csv(out_dir / "step1_parsed.csv", index=False)

    df      = prep_df(df_raw)
    configs = get_configs(df)

    if not configs:
        print("    [SKIP] no QC_05_xx_Bandgap_RMS columns found")
        return None

    # ---- PDF report (step_021 / ReportLab) --------------------------------
    if HAS_PDF:
        for grp in ("A", "B"):
            out_pdf = str(out_dir / f"Group{grp}_report.pdf")
            try:
                build_pdf(df, grp, out_pdf)
                print(f"    PDF  Group {grp} -> Group{grp}_report.pdf")
            except Exception as exc:
                print(f"    [WARN] PDF Group {grp}: {exc}")

    # ---- Boxplot (step_022 / matplotlib) ----------------------------------
    for grp in ("A", "B"):
        out_png = str(out_dir / f"boxplot_Group{grp}.png")
        try:
            plot_group(df[df["group"] == grp], configs, grp, out_png)
            print(f"    Plot Group {grp} -> boxplot_Group{grp}.png")
        except Exception as exc:
            print(f"    [WARN] Boxplot Group {grp}: {exc}")

    return df


# ---------------------------------------------------------------------------
# Fleet-wide combined analysis
# ---------------------------------------------------------------------------

def process_combined(board_sessions: list) -> None:
    """
    Pool all per-board DataFrames, save a merged CSV, and generate
    fleet-wide boxplots showing the RMS distribution across every board.

    board_sessions: list of (session_label: str, df: pd.DataFrame)
    """
    combined_dir = RESULTS_DIR / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    # Tag each row with its session label before concatenating
    tagged = []
    for label, df in board_sessions:
        tmp = df.copy()
        tmp.insert(0, "session", label)
        tagged.append(tmp)

    merged = pd.concat(tagged, ignore_index=True, sort=False)
    merged["channel"] = pd.to_numeric(merged["channel"], errors="coerce")
    merged = merged.dropna(subset=["channel"])
    merged["channel"] = merged["channel"].astype(int)
    merged["group"]   = merged["channel"].apply(assign_group)

    merged_csv = combined_dir / "all_boards_merged.csv"
    merged.to_csv(merged_csv, index=False)
    n_sessions = merged["session"].nunique()
    print(f"\n  [Combined] {len(merged)} rows from {n_sessions} board-sessions"
          f" -> all_boards_merged.csv")

    configs = get_configs(merged)
    for grp in ("A", "B"):
        out_png = str(combined_dir / f"combined_boxplot_Group{grp}.png")
        try:
            plot_group(merged[merged["group"] == grp], configs, grp, out_png)
            print(f"  [Combined] Plot Group {grp} -> combined_boxplot_Group{grp}.png")
        except Exception as exc:
            print(f"  [Combined] [WARN] Boxplot Group {grp}: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Discover all QC report CSVs (covers *_RT_QC, *_LN_QC, etc.)
    csv_files = sorted(BASE_DIR.glob("*_QC/**/report_FEMB*.csv"))
    print(f"Found {len(csv_files)} report_FEMB CSV files\n{'=' * 70}")

    board_sessions = []

    for csv_path in csv_files:
        qc_folder = csv_path.parent.parent.name   # the *_QC folder
        test_time = extract_test_time(qc_folder)
        board_id  = read_board_id(csv_path)
        label     = f"{fs_safe(board_id)}_{test_time}"
        out_dir   = RESULTS_DIR / label

        print(f"\n[{label}]")
        print(f"  Source : {csv_path.relative_to(BASE_DIR)}")
        print(f"  Output : CE_AI_results/{label}/")

        df = process_one(csv_path, out_dir)
        if df is not None:
            board_sessions.append((label, df))

    # Summary
    print(f"\n{'=' * 70}")
    print(f"Processed {len(board_sessions)} / {len(csv_files)} files successfully.")

    # Fleet-wide combined view
    if len(board_sessions) > 1:
        print("\n[Combined] Generating fleet-wide analysis...")
        process_combined(board_sessions)

    print(f"\nAll done.\nResults -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
