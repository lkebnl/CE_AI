import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
STEP2_CSV = r"C:\Users\lke\Desktop\CE_AI\rms_step2_output.csv"

# 👇 选一个配置列（从 csv 里复制列名）
CONFIG_COL = "QC_05_01_Bandgap_RMS__SE_200mVBL_4_7mVfC_0_5us_DAC0x10"

OUT_DIR = r"C:\Users\lke\Desktop\CE_AI\threshold_sweep"
USE_ROBUST_Z = True   # True: median/MAD; False: mean/std
THRESHOLDS = [3.0, 3.5, 4.0, 4.5, 5.0]
# ==============================

os.makedirs(OUT_DIR, exist_ok=True)

def assign_group(ch):
    if (0 <= ch <= 15) or (48 <= ch <= 79) or (112 <= ch <= 127):
        return "Group_A"
    return "Group_B"

def robust_z(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad
    if (not np.isfinite(scale)) or scale < eps:
        return np.zeros_like(x), med, scale
    return (x - med) / scale, med, scale

def classic_z(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sigma = np.nanstd(x)
    if (not np.isfinite(sigma)) or sigma < eps:
        return np.zeros_like(x), mu, sigma
    return (x - mu) / sigma, mu, sigma

def main():
    df = pd.read_csv(STEP2_CSV)
    df.columns = df.columns.astype(str).str.replace("\ufeff","", regex=False).str.strip()

    if "channel" not in df.columns:
        raise KeyError("CSV 里找不到 channel 列")

    df["channel"] = pd.to_numeric(df["channel"], errors="coerce")
    df = df.sort_values("channel")

    if CONFIG_COL not in df.columns:
        raise ValueError(f"找不到配置列: {CONFIG_COL}")

    # 单板/多板：如果有 board_id，就按板分别做；否则当一个板
    if "board_id" not in df.columns:
        df["board_id"] = "board_1"

    df["group"] = df["channel"].apply(assign_group)

    # 输出汇总表
    summary_rows = []

    for board_id, dboard in df.groupby("board_id"):
        for group_name, g in dboard.groupby("group"):
            g = g.sort_values("channel")
            ch = g["channel"].to_numpy(dtype=int)
            rms = pd.to_numeric(g[CONFIG_COL], errors="coerce").to_numpy(dtype=float)

            if USE_ROBUST_Z:
                z, center, scale = robust_z(rms)
                z_name = "robust_z"
            else:
                z, center, scale = classic_z(rms)
                z_name = "classic_z"

            # --------- 统计不同阈值下超限情况 ---------
            for k in THRESHOLDS:
                mask = np.abs(z) > k
                cnt = int(np.sum(mask))
                chans = ch[mask].tolist()
                summary_rows.append({
                    "board_id": board_id,
                    "group": group_name,
                    "config": CONFIG_COL,
                    "z_type": z_name,
                    "threshold": k,
                    "n_exceed": cnt,
                    "channels_exceed": ",".join(map(str, chans)) if cnt > 0 else ""
                })

            # --------- 图1：直方图 + 阈值线（在RMS轴上显示） ---------
            # 阈值线对应的 RMS 值：center ± k*scale
            plt.figure()
            plt.hist(rms[~np.isnan(rms)], bins=15, density=False)
            for k in THRESHOLDS:
                left = center - k * scale
                right = center + k * scale
                plt.axvline(left, linestyle="--")
                plt.axvline(right, linestyle="--")
            plt.xlabel("RMS")
            plt.ylabel("count")
            plt.title(f"{board_id} {group_name} RMS hist ({z_name})\n{os.path.basename(CONFIG_COL)[:50]}...")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{board_id}_{group_name}_hist.png"), dpi=220)
            plt.close()

            # --------- 图2：z vs channel + 阈值线（更直观） ---------
            plt.figure()
            plt.plot(ch, z, marker="o", markersize=3)
            for k in THRESHOLDS:
                plt.axhline(k, linestyle="--")
                plt.axhline(-k, linestyle="--")
            plt.xlabel("channel")
            plt.ylabel(f"|{z_name}|")
            plt.title(f"{board_id} {group_name} z vs channel ({z_name})")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{board_id}_{group_name}_z_vs_channel.png"), dpi=220)
            plt.close()

    summary = pd.DataFrame(summary_rows)

    # 额外输出一个“每组每阈值 n_exceed”透视表，方便一眼比较
    pivot = summary.pivot_table(
        index=["board_id", "group", "z_type"],
        columns="threshold",
        values="n_exceed",
        aggfunc="first"
    ).reset_index()

    out_summary = os.path.join(OUT_DIR, "threshold_summary_long.csv")
    out_pivot = os.path.join(OUT_DIR, "threshold_summary_pivot.csv")
    summary.to_csv(out_summary, index=False)
    pivot.to_csv(out_pivot, index=False)

    print("完成 ✅")
    print("图输出目录:", OUT_DIR)
    print("长表统计:", out_summary)
    print("透视表:", out_pivot)

if __name__ == "__main__":
    main()