import re
from pathlib import Path
import pandas as pd

def _to_float(x: str):
    try:
        return float(x)
    except Exception:
        return None

def parse_bandgap_rms_step1(file_path: str) -> pd.DataFrame:
    """
    Step1: Parse ONE report file (your semi-structured 'CSV') and extract
    QC_05_xx_Bandgap_RMS lines that contain '128-Ch Distribution'.

    Output (wide table):
      board_id | channel | <rms_col_1> | <rms_col_2> | ...

    Notes:
    - Assumes each RMS entry provides exactly 128 values after '128-Ch Distribution'.
    - If a line has fewer/more, it will be skipped with a warning.
    """
    file_path = str(file_path)
    board_id = None
    rms_cols = {}  # col_name -> list[128 floats]

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue

            # Board ID (example: "SLOT1_FEMBID,BNL_FEMB_IO-1826-1K_00002")
            if line.startswith("SLOT") and "FEMBID" in line and board_id is None:
                parts = [p.strip() for p in line.split(",", 1)]
                if len(parts) == 2:
                    board_id = parts[1].strip()

            # We only target RMS lines in QC_05_xx_Bandgap_RMS with a 128-Ch Distribution
            if "Bandgap_RMS" not in line:
                continue
            if "128-Ch Distribution" not in line:
                continue

            # Split by comma (the file is "CSV-like" with comma separators)
            toks = [t.strip() for t in line.split(",")]

            # Example tokens:
            # [0]=QC_05_01_Bandgap_RMS
            # [1]=SE_200mVBL_4_7mVfC_0_5us_DAC0x10  (condition/mode)
            # somewhere ... "128-Ch Distribution", then 128 numbers
            try:
                qc_name = toks[0]
                condition = toks[1] if len(toks) > 1 else "UNKNOWN"

                idx = toks.index("128-Ch Distribution")
                vals = toks[idx + 1 : idx + 1 + 128]
                if len(vals) != 128:
                    print(f"[WARN] {Path(file_path).name}:{lineno} -> "
                          f"Expected 128 values, got {len(vals)}. Skipping this entry.")
                    continue

                nums = [_to_float(v) for v in vals]
                if any(v is None for v in nums):
                    bad = sum(v is None for v in nums)
                    print(f"[WARN] {Path(file_path).name}:{lineno} -> "
                          f"{bad} non-numeric values in distribution. Skipping this entry.")
                    continue

                # Create a clean column name
                # e.g. "QC_05_01__SE_200mVBL_4_7mVfC_0_5us_DAC0x10"
                col = f"{qc_name}__{condition}"
                rms_cols[col] = nums

            except ValueError:
                # "128-Ch Distribution" not found in toks (shouldn't happen given earlier check)
                continue

    if board_id is None:
        board_id = Path(file_path).stem  # fallback

    if not rms_cols:
        raise ValueError(
            f"No Bandgap_RMS 128-Ch Distribution entries found in {file_path}. "
            f"Check that QC_05_xx_Bandgap_RMS lines exist and include '128-Ch Distribution'."
        )

    # Build wide dataframe: 128 rows (channels) + columns for each RMS condition
    out = pd.DataFrame({"channel": list(range(128))})
    out.insert(0, "board_id", board_id)

    for col, nums in rms_cols.items():
        out[col] = nums

    return out


def parse_many_files_step1(file_paths) -> pd.DataFrame:
    """
    Parse multiple files and concatenate into one big table:
      (board_id, channel) as keys, plus RMS columns.
    """
    dfs = [parse_bandgap_rms_step1(p) for p in file_paths]
    # Align columns across boards (missing columns will be NaN)
    return pd.concat(dfs, ignore_index=True, sort=False)


# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    # single file
    df1 = parse_bandgap_rms_step1("./09_17_27_55_CTS_BNL_S0BNL_FEMB_IO-1865-1K_00016_S1BNL_FEMB_IO-1865-1K-00020_RT_QC/FEMBBNL_FEMB_IO-1865-1K_00016_S0/report_FEMB_0_slot0.csv")
    print(df1.shape)
    print(df1.head())
    df1.to_csv("./09_17_27_55_CTS_BNL_S0BNL_FEMB_IO-1865-1K_00016_S1BNL_FEMB_IO-1865-1K-00020_RT_QC/rms_step1_output.csv", index=False)

    # multiple files (put your 10 board files here)
    # files = [
    #   "/mnt/data/report_FEMB_1_slot1.csv",
    #   "/mnt/data/report_FEMB_2_slot1.csv",
    #   ...
    # ]
    # df_all = parse_many_files_step1(files)
    # print(df_all.shape)