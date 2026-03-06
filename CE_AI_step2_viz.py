import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
STEP2_CSV = r"C:\Users\lke\Desktop\CE_AI\rms_step2_output.csv"
CONFIG_COL = "QC_05_01_Bandgap_RMS__SE_200mVBL_4_7mVfC_0_5us_DAC0x10"
OUT_DIR = r"C:\Users\lke\Desktop\CE_AI\single_config_grouped"
# ==============================

os.makedirs(OUT_DIR, exist_ok=True)

def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad < 1e-12:
        return np.zeros_like(x)
    return (x - med) / (1.4826 * mad)

def assign_group(ch):
    if (0 <= ch <= 15) or (48 <= ch <= 79) or (112 <= ch <= 127):
        return "Group_A"
    else:
        return "Group_B"

def main():
    df = pd.read_csv(STEP2_CSV)
    df["channel"] = pd.to_numeric(df["channel"], errors="coerce")
    df = df.sort_values("channel")

    if CONFIG_COL not in df.columns:
        raise ValueError("配置列不存在")

    df["group"] = df["channel"].apply(assign_group)

    for group_name, g in df.groupby("group"):
        rms = g[CONFIG_COL].values
        ch  = g["channel"].values
        z   = robust_z(rms)

        # 1️⃣ RMS vs channel
        plt.figure()
        plt.plot(ch, rms, marker="o")
        plt.xlabel("channel")
        plt.ylabel("RMS")
        plt.title(f"{group_name} RMS vs Channel")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{group_name}_rms_vs_channel.png"), dpi=200)
        plt.close()

        # 2️⃣ Histogram
        plt.figure()
        plt.hist(rms, bins=15)
        plt.xlabel("RMS")
        plt.ylabel("count")
        plt.title(f"{group_name} RMS Histogram")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{group_name}_hist.png"), dpi=200)
        plt.close()

        # 3️⃣ Z vs channel
        plt.figure()
        plt.plot(ch, z, marker="o")
        plt.axhline(3, linestyle="--")
        plt.axhline(-3, linestyle="--")
        plt.xlabel("channel")
        plt.ylabel("robust z")
        plt.title(f"{group_name} Z-score vs Channel")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{group_name}_z_vs_channel.png"), dpi=200)
        plt.close()

    print("分组单配置评估完成 ✅")
    print("输出目录:", OUT_DIR)

if __name__ == "__main__":
    main()