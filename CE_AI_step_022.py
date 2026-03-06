import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ==========================================================
# 参数
# ==========================================================
INPUT_CSV = r"C:\Users\lke\Desktop\CE_AI\09_17_27_55_CTS_BNL_S0BNL_FEMB_IO-1865-1K_00016_S1BNL_FEMB_IO-1865-1K-00020_RT_QC\rms_step1_output.csv"
OUT_PNG_A = r"C:\Users\lke\Desktop\CE_AI\09_17_27_55_CTS_BNL_S0BNL_FEMB_IO-1865-1K_00016_S1BNL_FEMB_IO-1865-1K-00020_RT_QC\boxplot_gain_GroupA.png"
OUT_PNG_B = r"C:\Users\lke\Desktop\CE_AI\09_17_27_55_CTS_BNL_S0BNL_FEMB_IO-1865-1K_00016_S1BNL_FEMB_IO-1865-1K-00020_RT_QC\boxplot_gain_GroupB.png"

FIGSIZE = (16, 6)
CAP_HALF_WIDTH = 0.15
TITLE_PREFIX = "RMS per Gain (Boxplot + Robust σ caps)"


# ==========================================================
# 分组
# ==========================================================
def assign_group(ch):
    if (0 <= ch <= 15) or (48 <= ch <= 79) or (112 <= ch <= 127):
        return "A"
    return "B"


def group_channel_desc(g):
    return "ch: 0–15, 48–79, 112–127" if g == "A" else "ch: 16–47, 80–111"


# ==========================================================
# 统计
# ==========================================================
def robust_mu_sigma(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan

    mu = np.median(x)
    mad = np.median(np.abs(x - mu))
    sigma = 1.4826 * mad

    if sigma < 1e-12 or not np.isfinite(sigma):
        sigma = np.std(x)
        if sigma < 1e-12 or not np.isfinite(sigma):
            sigma = 1.0

    return mu, sigma


def extract_gain(col):
    m = re.search(r"(\d+_\d+mVfC)", col)
    return m.group(1) if m else col


def gain_sort_key(g):
    m = re.match(r"(\d+)_(\d+)mVfC", g)
    if not m:
        return 1e9
    return int(m.group(1)) + int(m.group(2)) / (10 ** len(m.group(2)))


# ==========================================================
# σ 横帽
# ==========================================================
def draw_sigma_caps(ax, x, mu, sigma):
    if not np.isfinite(mu) or not np.isfinite(sigma):
        return

    rules = [(3, "green"), (5, "gold"), (6, "red")]

    for k, color in rules:
        y1 = mu + k * sigma
        y2 = mu - k * sigma
        ax.hlines(y1, x - CAP_HALF_WIDTH, x + CAP_HALF_WIDTH,
                  colors=color, linestyles="--", linewidth=1)
        ax.hlines(y2, x - CAP_HALF_WIDTH, x + CAP_HALF_WIDTH,
                  colors=color, linestyles="--", linewidth=1)


# ==========================================================
# 绘图
# ==========================================================
def plot_group(df_group, configs, group_name, out_png):

    items = []
    for col in configs:
        vals = pd.to_numeric(df_group[col], errors="coerce").values
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue

        gain = extract_gain(col)
        mu, sigma = robust_mu_sigma(vals)
        items.append((gain, vals, mu, sigma))

    items.sort(key=lambda t: gain_sort_key(t[0]))

    labels = [t[0] for t in items]
    data_list = [t[1] for t in items]
    mus = [t[2] for t in items]
    sigmas = [t[3] for t in items]

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # 关闭默认 outliers
    ax.boxplot(data_list, showfliers=False)

    # 固定Y轴
    ax.set_ylim(0, 80)

    # 画σ横帽
    for i, (mu, sigma) in enumerate(zip(mus, sigmas), start=1):
        draw_sigma_caps(ax, i, mu, sigma)

    # 手动计算 IQR outliers 并按σ上色
    for i, (vals, mu, sigma) in enumerate(zip(data_list, mus, sigmas), start=1):
        q1 = np.percentile(vals, 25)
        q3 = np.percentile(vals, 75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        for v in vals:
            if v < lower or v > upper:
                z = abs((v - mu) / sigma)
                if z >= 6:
                    color = "purple"
                elif z >= 5:
                    color = "red"
                else:
                    color = "black"

                ax.scatter(i, v, marker='x', color=color, s=25, zorder=5)

    # y 轴灰色虚线网格
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, color="0.75")

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("Gain")
    ax.set_ylabel("RMS")

    ax.set_title(f"{TITLE_PREFIX} | Group {group_name} ({group_channel_desc(group_name)})")

    legend_elements = [
        Line2D([0], [0], color='green', linestyle='--', lw=1, label='±3σ'),
        Line2D([0], [0], color='gold', linestyle='--', lw=1, label='±5σ'),
        Line2D([0], [0], color='red', linestyle='--', lw=1, label='±6σ'),
        Line2D([0], [0], marker='x', color='black', linestyle='None', label='IQR outlier'),
        Line2D([0], [0], marker='x', color='red', linestyle='None', label='>5σ outlier'),
        Line2D([0], [0], marker='x', color='purple', linestyle='None', label='>6σ outlier'),
    ]

    ax.legend(handles=legend_elements, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)

    print("Saved:", out_png)


# ==========================================================
# main
# ==========================================================
def main():
    df = pd.read_csv(INPUT_CSV)
    df["channel"] = pd.to_numeric(df["channel"], errors="coerce")
    df = df.dropna(subset=["channel"])
    df["channel"] = df["channel"].astype(int)
    df["group"] = df["channel"].apply(assign_group)

    configs = [c for c in df.columns if c.startswith("QC_05_") and "Bandgap_RMS" in c]

    plot_group(df[df["group"] == "A"], configs, "A", OUT_PNG_A)
    plot_group(df[df["group"] == "B"], configs, "B", OUT_PNG_B)


if __name__ == "__main__":
    main()

'''你将为我实现一个单文件 Python 脚本（或一个小项目），对 FEMB 单板 128 通道的 Bandgap_RMS 数据做 QA、统计与可视化，并输出两个箱线图（Group A / Group B）和（可选）PDF 报告。请严格按下面的规范实现并写好注释、可调参数集中在文件顶部、并包含运行说明与最小测试用例。

--- 输入数据（必须支持） ---
- 输入为 CSV 宽表（Step1 输出）。CSV 列：
  * channel: int (0..127)
  * 若干列：配置列，列名包含 'QC_05_' 且包含 'Bandgap_RMS'；每列包含 128 个 RMS 值（可能含 NaN）
- 示例列名： "QC_05_01__SE_200mVBL_4_7mVfC_0_5us_DAC0x10"（含 gain 字段 like 4_7mVfC）
- 如果文件中没有这些列，应抛错并打印友好提示。

--- 分组（固定规则） ---
- Group A: channel in [0..15] ∪ [48..79] ∪ [112..127]
- Group B: 其余通道

--- 统计核心（对每个 group、每个 configuration） ---
- Robust Gaussian:
  * mu = median(x)（排除 NaN）
  * sigma = 1.4826 * MAD（MAD = median(|x - mu|)）
  * 如果 sigma 不可用（非数或 < 1e-12），fallback 到 std(x)；仍不可用则 sigma=1.0
- per channel z = (x - mu) / sigma
- 颜色阈值：
  * 3σ: green
  * 5σ: yellow (或 gold)
  * 6σ: purple (or magenta)
- IQR 异常（boxplot outlier）定义按默认箱线图规则： x < Q1 - 1.5*IQR 或 x > Q3 + 1.5*IQR

--- 要输出的可视化（必须实现） ---
1) 两张箱线图 PNG：GroupA 与 GroupB（单图各一个）
   - 横轴：每个 configuration（但标签只显示 gain 部分，例如 "4_7mVfC"）
   - 纵轴：RMS，固定范围 0..80
   - 每个 configuration 画标准箱线图（不显示默认 fliers）
   - 叠加 robust μ ± 3σ/5σ/6σ 的“虚线横帽”（每个 configuration 在 mu±kσ 处画短横线，颜色分别为 green/gold/red/purple 对应 3/5/6）
   - IQR 异常点要由脚本单独计算并绘制：
     * 默认：普通 IQR 异常点用黑色 'x'
     * 若该异常点对应 |z| ≥ 5，涂红色 'x'
     * 若 |z| ≥ 6，涂紫色 'x'（紫色优先于红色）
   - 离群 marker 使用 'x'，大小适中
   - 添加灰色虚线网格（y 方向），图例放左上包含：±3σ/±5σ/±6σ 含义与离群点颜色说明
   - title 包含 Group 名称与该组 channel 范围（例如 "Group A (ch: 0–15,48–79,112–127)"）

2) 可选：对每 config 生成单页 PDF（若实现，非必须），布局按“overview + per-config 页”风格（非必须时可跳过）。

--- 输出文件（必须打印路径） ---
- ./output/boxplot_gain_GroupA.png
- ./output/boxplot_gain_GroupB.png

--- 健壮性与边界条件（必须处理） ---
- 如果某列全 NaN 或有效点 < 3：仍在图上保留位置，标注 “insufficient data” 文本，且 mu/sigma 按 fallback 计算（mu=median->nan->0，sigma fallback 到 std 或1.0）
- CSV 列名解析 gain 时若无法识别，横轴标签用原始列名的短版（最大 18 字）
- 所有数值绘图前做 np.nan_to_num / isfinite 处理以避免报错
- 脚本顶部集中配置项：INPUT_CSV、OUT_DIR、Y_LIMITS、是否画 PDF、阈值 3/5/6 与横帽宽度等

--- 可测试验收标准（automated） ---
1. 给定合成 CSV（128 行 channel 0..127，3 个配置列），脚本应输出两个 PNG，且文件存在且大小>0
2. 视觉检查：
   - y 轴范围为 0..80
   - 每个箱线图下方有一个或多个 'x' (若制造 outliers)
   - legend 在左上角，文字包含 ±3σ ±5σ ±6σ 和 outlier 说明
3. 数值一致性：
   - 对某个 config 手动算 mu/sigma 后，脚本绘制的横帽位置应和 mu±k*sigma 相符（误差 < 1e-6）
4. 健壮性：
   - 对包含 NaN 的列不崩溃
   - 对于某 config 少于 5 个有效点时脚本仍能完成并在图上标注“insufficient data”

--- 额外要求（可选，但强烈建议） ---
- 提供 README（含运行样例）
- 提供 minimal unit test：对合成数据断言生成图片路径存在
- 注释清晰、代码风格整齐，所有可调参数置顶

--- 交付要求 ---
- 给出单文件 Python 脚本，依赖列出（pandas, numpy, matplotlib, scipy optional）
- 返回运行说明与测试示例（如何构造合成 CSV）
- 若实现了 PDF 报告，说明其依赖（reportlab 等）

请开始实现并且在代码里注释关键步骤与容错处理点。实现完成后请给出如何验证结果的短步骤（3 条以内）。'''