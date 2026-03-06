import os
import re
import math
import datetime
import numpy as np
import pandas as pd
from scipy import stats

from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib import colors


# ==========================================================
# 0) 可调参数（集中配置）
# ==========================================================

# ---------- 路径 ----------
INPUT_CSV = r"C:\Users\lke\Desktop\CE_AI\rms_step1_output.csv"   # Step1输出（宽表）
OUT_DIR   = r"C:\Users\lke\Desktop\CE_AI\gaussian_reports"      # 输出目录

# ---------- 三道阈值：绿 / 橙 / 红 (3 / 4 / 5 sigma) ----------
GREEN_Z  = 3.0   # |z| >= 3  绿（轻微异常）
ORANGE_Z = 4.0   # |z| >= 4  橙（告警）
RED_Z    = 5.0   # |z| >= 5  红（严重错误）

# ---------- 坐标范围 ----------
# z vs channel 图 y 轴固定范围
Z_YMIN = -6.0
Z_YMAX =  6.0

# RMS（直方图 & QQ图）范围策略
# True  -> 手动用 X_MIN/X_MAX
# False -> 自动：按组(A/B)汇总所有配置，用分位数给“合理范围”
USE_MANUAL_RMS_RANGE = False
X_MIN = 0.0
X_MAX = 15.0

# 自动范围参数（仅 USE_MANUAL_RMS_RANGE=False 生效）
AUTO_Q_LOW    = 0.01   # 1% 分位
AUTO_Q_HIGH   = 0.99   # 99% 分位
AUTO_PAD_FRAC = 0.05   # 额外留白比例

# ---------- 绘图参数 ----------
HIST_BINS = 18

# 刻度数量
HIST_X_TICKS = 5
HIST_Y_TICKS = 4
QQ_X_TICKS   = 5
QQ_Y_TICKS   = 5
Z_X_TICKS    = 8
Z_Y_TICKS    = 6

# Summary 框里最多显示的通道数（>=4σ / >=5σ）
SUMMARY_MAX_SHOW = 14

# Overview：Group内64ch，两列各多少行（默认 32+32）
OVERVIEW_ROWS_PER_COL = 32

# 页面边距与间隙
PAGE_MARGIN_INCH = 0.55
GAP = 10

# 字体
FONT_MAIN = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

# 颜色（统一主题）
COLOR_TEXT_SUB = colors.HexColor("#444444")
COLOR_GRID     = colors.HexColor("#E6E6E6")
COLOR_BORDER   = colors.HexColor("#D0D0D0")
COLOR_NORMAL   = colors.HexColor("#777777")


# ==========================================================
# 1) 业务逻辑 / 工具函数
# ==========================================================

def assign_group(ch: int) -> str:
    """A组: 0-15, 48-79, 112-127; 其余为B组"""
    if (0 <= ch <= 15) or (48 <= ch <= 79) or (112 <= ch <= 127):
        return "A"
    return "B"

def qc_index(s: str) -> int:
    m = re.search(r"QC_05_(\d+)", s)
    return int(m.group(1)) if m else 9999

def qc_short(s: str) -> str:
    """把很长的配置名压缩成 'QC_05_XX' 形式"""
    m = re.search(r"(QC_05_\d+)", s)
    return m.group(1) if m else s[:18]

def robust_center_scale(x: np.ndarray, eps: float = 1e-12):
    """
    robust mu/sigma:
      mu = median
      sigma = 1.4826*MAD
    若MAD退化，fallback到std；再退化用1.0
    """
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad

    if (not np.isfinite(scale)) or scale < eps:
        scale = np.nanstd(x)
        if (not np.isfinite(scale)) or scale < eps:
            scale = 1.0
    if not np.isfinite(med):
        med = 0.0
    return float(med), float(scale)

def z_level_color(absz: float):
    """
    返回 (level_name, reportlab_color)
    NORMAL: <3σ
    GREEN : [3,4)
    ORANGE: [4,5)
    RED   : >=5
    """
    if absz >= RED_Z:
        return "RED", colors.red
    if absz >= ORANGE_Z:
        return "ORANGE", colors.orange
    if absz >= GREEN_Z:
        return "GREEN", colors.green
    return "NORMAL", COLOR_NORMAL

def safe_float(v, default=0.0):
    try:
        if v is None:
            return default
        v = float(v)
        return v if np.isfinite(v) else default
    except Exception:
        return default

def compute_group_rms_range(df_group: pd.DataFrame, configs: list[str]):
    """
    RMS 轴范围：
    - 手动：X_MIN/X_MAX
    - 自动：组内所有配置汇总，用分位数截断出“合理范围”
    """
    if USE_MANUAL_RMS_RANGE:
        xmin, xmax = float(X_MIN), float(X_MAX)
        if np.isfinite(xmin) and np.isfinite(xmax) and xmax > xmin:
            return xmin, xmax

    vals = []
    for col in configs:
        v = pd.to_numeric(df_group[col], errors="coerce").to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            vals.append(v)

    if not vals:
        return 0.0, 1.0

    allv = np.concatenate(vals)
    lo = float(np.quantile(allv, AUTO_Q_LOW))
    hi = float(np.quantile(allv, AUTO_Q_HIGH))

    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi <= lo:
        lo = float(np.nanmin(allv))
        hi = float(np.nanmax(allv))
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or hi <= lo:
            return 0.0, 1.0

    pad = (hi - lo) * AUTO_PAD_FRAC
    return lo - pad, hi + pad


# ==========================================================
# 2) 绘制基础组件（统一页眉/页脚/坐标轴）
# ==========================================================

def draw_box(c, x, y, w, h, stroke=1, fill=0, stroke_color=COLOR_BORDER, fill_color=None):
    c.setStrokeColor(stroke_color)
    if fill and fill_color is not None:
        c.setFillColor(fill_color)
    c.rect(x, y, w, h, stroke=stroke, fill=fill)

def draw_page_header_footer(c, W, H, margin, group_name, config_name, page_label, rms_range, total_pages_hint=None):
    """
    统一页眉/页脚。config_name 可以为空（overview 页）。
    """
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Header
    header_h = 0.48 * inch
    y_top = H - margin

    c.setFont(FONT_BOLD, 14)
    c.setFillColor(colors.black)
    title = f"FEMB RMS QA Report  |  Group {group_name}"
    c.drawString(margin, y_top - 16, title)

    c.setFont(FONT_MAIN, 9)
    c.setFillColor(COLOR_TEXT_SUB)
    if config_name:
        c.drawString(margin, y_top - 34, f"Configuration: {config_name}")
    else:
        c.drawString(margin, y_top - 34, "Overview (max |z| across configurations)")

    xr0, xr1 = rms_range
    c.drawRightString(W - margin, y_top - 34,
                      f"RMS range: [{xr0:.4g}, {xr1:.4g}]   |   Thresholds: 3σ/4σ/5σ   |   {now}")

    # Separator line
    c.setStrokeColor(COLOR_BORDER)
    c.line(margin, y_top - header_h, W - margin, y_top - header_h)

    # Footer
    footer_h = 0.28 * inch
    y_bot = margin - footer_h + 10

    c.setStrokeColor(COLOR_BORDER)
    c.line(margin, y_bot + 12, W - margin, y_bot + 12)

    c.setFont(FONT_MAIN, 8)
    c.setFillColor(COLOR_TEXT_SUB)
    c.drawString(margin, y_bot, "Legend: NORMAL(<3σ)=gray, GREEN(≥3σ)=green, ORANGE(≥4σ)=orange, RED(≥5σ)=red")
    if total_pages_hint:
        c.drawRightString(W - margin, y_bot, f"{page_label} / {total_pages_hint}")
    else:
        c.drawRightString(W - margin, y_bot, page_label)

def draw_axes_with_ticks(c, x, y, w, h,
                         xmin, xmax, ymin, ymax,
                         x_ticks=5, y_ticks=5,
                         font_size=6,
                         x_fmt="{:.2f}",
                         y_fmt="{:.2f}",
                         x_label=None, y_label=None,
                         grid=True):
    """在框 (x,y,w,h) 画刻度+网格+数值（ReportLab 手动画轴）"""
    if (not np.isfinite(xmin)) or (not np.isfinite(xmax)) or xmax <= xmin:
        return
    if (not np.isfinite(ymin)) or (not np.isfinite(ymax)) or ymax <= ymin:
        return

    c.setFont(FONT_MAIN, font_size)
    c.setFillColor(colors.black)
    c.setStrokeColor(colors.black)

    # grid + x ticks
    for i in range(x_ticks + 1):
        val = xmin + (xmax - xmin) * i / x_ticks
        xpos = x + (val - xmin) / (xmax - xmin) * w

        if grid and i not in (0, x_ticks):
            c.setStrokeColor(COLOR_GRID)
            c.line(xpos, y, xpos, y + h)
            c.setStrokeColor(colors.black)

        c.line(xpos, y, xpos, y - 4)
        c.drawCentredString(xpos, y - 12, x_fmt.format(val))

    # grid + y ticks
    for i in range(y_ticks + 1):
        val = ymin + (ymax - ymin) * i / y_ticks
        ypos = y + (val - ymin) / (ymax - ymin) * h

        if grid and i not in (0, y_ticks):
            c.setStrokeColor(COLOR_GRID)
            c.line(x, ypos, x + w, ypos)
            c.setStrokeColor(colors.black)

        c.line(x, ypos, x - 4, ypos)
        c.drawRightString(x - 6, ypos - 2, y_fmt.format(val))

    # labels
    if x_label:
        c.setFont(FONT_MAIN, font_size + 1)
        c.drawCentredString(x + w / 2, y - 26, x_label)
    if y_label:
        c.setFont(FONT_MAIN, font_size + 1)
        c.drawString(x - 44, y + h + 4, y_label)


# ==========================================================
# 3) 图表绘制（Histogram / QQ / z-vs-channel / tables）
# ==========================================================

def draw_summary_box(c, x, y, w, h, ch_ge4, ch_ge5, max_show=SUMMARY_MAX_SHOW):
    draw_box(c, x, y, w, h)
    pad = 8

    c.setFont(FONT_BOLD, 10)
    c.setFillColor(colors.black)
    c.drawString(x + pad, y + h - 16, "Summary (this configuration)")

    c.setFont(FONT_MAIN, 8)

    # >=5σ
    c.setFillColor(colors.red)
    c.drawString(x + pad, y + h - 34, f"|z| ≥ {RED_Z:.0f}σ (RED):")
    c.setFillColor(colors.black)
    txt5 = "None" if len(ch_ge5) == 0 else ", ".join(map(str, ch_ge5[:max_show]))
    if len(ch_ge5) > max_show:
        txt5 += f", +{len(ch_ge5) - max_show} more"
    c.drawString(x + 160, y + h - 34, txt5)

    # >=4σ
    c.setFillColor(colors.orange)
    c.drawString(x + pad, y + h - 50, f"|z| ≥ {ORANGE_Z:.0f}σ (ORANGE):")
    c.setFillColor(colors.black)
    txt4 = "None" if len(ch_ge4) == 0 else ", ".join(map(str, ch_ge4[:max_show]))
    if len(ch_ge4) > max_show:
        txt4 += f", +{len(ch_ge4) - max_show} more"
    c.drawString(x + 160, y + h - 50, txt4)

    c.setFillColor(COLOR_TEXT_SUB)
    c.setFont(FONT_MAIN, 7)
    c.drawString(x + pad, y + 8, "Robust Gaussian: mu=median, sigma=1.4826*MAD (fallback std, then 1.0).")

def draw_hist_with_gauss(c, x, y, w, h, data, mu, sigma, x_min, x_max):
    """
    直方图 density + Gaussian 拟合 + 3/4/5σ 竖线
    坐标范围使用组内统一 x_min/x_max（而不是 mu±6sigma）。
    """
    draw_box(c, x, y, w, h)
    pad = 6

    c.setFont(FONT_BOLD, 9)
    c.setFillColor(colors.black)
    c.drawString(x + pad, y + h - 12, "RMS histogram (density) + Gaussian fit")

    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]

    if data.size < 5:
        c.setFont(FONT_MAIN, 9)
        c.setFillColor(COLOR_TEXT_SUB)
        c.drawString(x + pad, y + h / 2, "Not enough valid data (need >= 5) for histogram.")
        return

    if (not np.isfinite(x_min)) or (not np.isfinite(x_max)) or x_max <= x_min:
        x_min, x_max = float(np.min(data)), float(np.max(data))
        if x_max <= x_min:
            x_min -= 1.0
            x_max += 1.0

    hist, edges = np.histogram(data, bins=HIST_BINS, range=(x_min, x_max), density=True)
    hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)

    # gaussian curve for scale reference
    xs = np.linspace(x_min, x_max, 240)
    pdf = stats.norm.pdf(xs, loc=mu, scale=sigma) if (np.isfinite(mu) and np.isfinite(sigma) and sigma > 0) else np.zeros_like(xs)
    pdf = np.nan_to_num(pdf, nan=0.0, posinf=0.0, neginf=0.0)

    maxy = float(max(np.max(hist) if hist.size else 0.0, np.max(pdf) if pdf.size else 0.0))
    if (not np.isfinite(maxy)) or maxy <= 0:
        c.setFont(FONT_MAIN, 9)
        c.setFillColor(COLOR_TEXT_SUB)
        c.drawString(x + pad, y + h / 2, "Histogram is empty in the current RMS range.")
        return

    # plot area
    ax_x = x + 14
    ax_y = y + 18
    ax_w = w - 22
    ax_h = h - 40

    def X(v): return ax_x + (v - x_min) / (x_max - x_min) * ax_w
    def Y(v): return ax_y + (v / (maxy * 1.15)) * ax_h

    # bars
    c.setFillColor(colors.HexColor("#DDDDDD"))
    for i in range(len(hist)):
        bx0, bx1 = float(edges[i]), float(edges[i + 1])
        bar_h = float(hist[i])
        if (not np.isfinite(bar_h)) or bar_h <= 0:
            continue
        x0 = X(bx0)
        x1 = X(bx1)
        hh = Y(bar_h) - ax_y
        if hh <= 0 or (not np.isfinite(hh)):
            continue
        c.rect(x0, ax_y, max(0.7, x1 - x0), hh, stroke=0, fill=1)

    # gaussian
    if np.isfinite(sigma) and sigma > 0:
        c.setStrokeColor(colors.black)
        c.setLineWidth(1)
        for (x1, y1), (x2, y2) in zip(zip(xs[:-1], pdf[:-1]), zip(xs[1:], pdf[1:])):
            if not (np.isfinite(y1) and np.isfinite(y2)):
                continue
            c.line(X(x1), Y(y1), X(x2), Y(y2))

        # 3/4/5σ vertical lines at mu±k*sigma
        for k, colr in [(GREEN_Z, colors.green), (ORANGE_Z, colors.orange), (RED_Z, colors.red)]:
            for val in (mu - k * sigma, mu + k * sigma):
                if x_min <= val <= x_max and np.isfinite(val):
                    c.setStrokeColor(colr)
                    c.setDash(4, 3)
                    c.line(X(val), ax_y, X(val), ax_y + ax_h)
        c.setDash()

    # axes
    draw_axes_with_ticks(
        c, ax_x, ax_y, ax_w, ax_h,
        xmin=x_min, xmax=x_max,
        ymin=0.0, ymax=maxy * 1.15,
        x_ticks=HIST_X_TICKS, y_ticks=HIST_Y_TICKS,
        x_fmt="{:.3g}", y_fmt="{:.3g}",
        x_label="RMS", y_label="density",
        grid=True
    )

    c.setFont(FONT_MAIN, 8)
    c.setFillColor(COLOR_TEXT_SUB)
    c.drawString(x + pad, y + 6, f"mu={safe_float(mu):.4g}, sigma={safe_float(sigma):.4g}")

def draw_qq_plot(c, x, y, w, h, data, mu, sigma, x_min, x_max):
    """
    Q–Q 图：x=理论分位数 (映射到 RMS 单位), y=样本分位数 (RMS)
    坐标固定为组内统一 x_min/x_max，并画 y=x 参考线
    """
    draw_box(c, x, y, w, h)
    pad = 6

    c.setFont(FONT_BOLD, 9)
    c.setFillColor(colors.black)
    c.drawString(x + pad, y + h - 12, "Q-Q plot (Normal)")

    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]

    if data.size < 5 or (not np.isfinite(mu)) or (not np.isfinite(sigma)) or sigma <= 0:
        c.setFont(FONT_MAIN, 9)
        c.setFillColor(COLOR_TEXT_SUB)
        c.drawString(x + pad, y + h / 2, "Not enough data for Q-Q plot.")
        return

    if (not np.isfinite(x_min)) or (not np.isfinite(x_max)) or x_max <= x_min:
        x_min, x_max = float(np.min(data)), float(np.max(data))
        if x_max <= x_min:
            x_min -= 1.0
            x_max += 1.0

    # plot area
    ax_x = x + 14
    ax_y = y + 18
    ax_w = w - 22
    ax_h = h - 40

    d = np.sort(data)
    n = len(d)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theo = stats.norm.ppf(probs, loc=mu, scale=sigma)

    def X(v): return ax_x + (v - x_min) / (x_max - x_min) * ax_w
    def Y(v): return ax_y + (v - x_min) / (x_max - x_min) * ax_h

    # y=x reference
    c.setStrokeColor(colors.red)
    c.setDash(3, 3)
    c.line(X(x_min), Y(x_min), X(x_max), Y(x_max))
    c.setDash()

    # points
    for t, s in zip(theo, d):
        if not (np.isfinite(t) and np.isfinite(s)):
            continue
        if (t < x_min) or (t > x_max) or (s < x_min) or (s > x_max):
            continue
        zz = (s - mu) / sigma
        _, colr = z_level_color(abs(zz))
        c.setFillColor(colr)
        c.circle(X(t), Y(s), 2.0, stroke=0, fill=1)

    draw_axes_with_ticks(
        c, ax_x, ax_y, ax_w, ax_h,
        xmin=x_min, xmax=x_max,
        ymin=x_min, ymax=x_max,
        x_ticks=QQ_X_TICKS, y_ticks=QQ_Y_TICKS,
        x_fmt="{:.3g}", y_fmt="{:.3g}",
        x_label="theoretical quantile (RMS)", y_label="sample quantile (RMS)",
        grid=True
    )

def draw_z_vs_channel(c, x, y, w, h, ch, z):
    """z vs channel：固定y轴 + 3/4/5σ 线 + 网格刻度"""
    draw_box(c, x, y, w, h)
    pad = 6

    c.setFont(FONT_BOLD, 9)
    c.setFillColor(colors.black)
    c.drawString(x + pad, y + h - 12, "Robust z vs channel")

    ch = np.asarray(ch)
    z = np.asarray(z, dtype=float)

    if (not np.isfinite(Z_YMIN)) or (not np.isfinite(Z_YMAX)) or (Z_YMAX <= Z_YMIN):
        c.setFont(FONT_MAIN, 9)
        c.setFillColor(COLOR_TEXT_SUB)
        c.drawString(x + pad, y + h / 2, "Invalid Z_YMIN/Z_YMAX range.")
        return

    ax_x = x + 14
    ax_y = y + 18
    ax_w = w - 22
    ax_h = h - 40

    def Xc(chan): return ax_x + (chan - 0.0) / (127.0 - 0.0) * ax_w
    def Yc(val):  return ax_y + (val - Z_YMIN) / (Z_YMAX - Z_YMIN) * ax_h

    # threshold lines
    for k, colr in [(GREEN_Z, colors.green), (ORANGE_Z, colors.orange), (RED_Z, colors.red)]:
        c.setStrokeColor(colr)
        c.setDash(4, 3)
        c.line(ax_x, Yc(k), ax_x + ax_w, Yc(k))
        c.line(ax_x, Yc(-k), ax_x + ax_w, Yc(-k))
    c.setDash()

    # points
    for chan, zz in zip(ch, z):
        if not np.isfinite(zz):
            continue
        lvl, colr = z_level_color(abs(zz))
        r = 3.0 if lvl == "RED" else (2.7 if lvl == "ORANGE" else (2.5 if lvl == "GREEN" else 2.2))
        zz_plot = float(np.clip(zz, Z_YMIN, Z_YMAX))
        c.setFillColor(colr)
        c.circle(Xc(chan), Yc(zz_plot), r, stroke=0, fill=1)

    draw_axes_with_ticks(
        c, ax_x, ax_y, ax_w, ax_h,
        xmin=0.0, xmax=127.0,
        ymin=Z_YMIN, ymax=Z_YMAX,
        x_ticks=Z_X_TICKS, y_ticks=Z_Y_TICKS,
        x_fmt="{:.0f}", y_fmt="{:.1f}",
        x_label="channel", y_label="z",
        grid=True
    )

def draw_flag_table(c, x, y, w, h, rows):
    """
    表格：列出 >=3σ 的通道（按|z|排序），包含 channel、RMS、z、level
    rows: list of (ch, rms, z)
    """
    draw_box(c, x, y, w, h)
    pad = 8

    c.setFont(FONT_BOLD, 9)
    c.setFillColor(colors.black)
    c.drawString(x + pad, y + h - 14, "Flagged channels (|z| ≥ 3σ)")

    c.setFont(FONT_MAIN, 8)
    c.setFillColor(COLOR_TEXT_SUB)
    c.drawString(x + pad, y + h - 28, f"Sorted by |z| descending. Showing as many as fit in table.")

    # column layout
    headers = ["Ch", "RMS", "z", "Level"]
    col_fracs = [0.10, 0.30, 0.20, 0.20]  # remainder is right padding
    table_top = y + h - 40
    row_h = 12

    # header row
    c.setStrokeColor(COLOR_BORDER)
    c.line(x + pad, table_top, x + w - pad, table_top)

    cx = x + pad
    c.setFont(FONT_BOLD, 8)
    c.setFillColor(colors.black)
    for name, frac in zip(headers, col_fracs):
        c.drawString(cx, table_top - 10, name)
        cx += (w - 2 * pad) * frac

    # header underline
    c.line(x + pad, table_top - 14, x + w - pad, table_top - 14)

    # rows
    ycur = table_top - 26
    max_rows_fit = int((ycur - (y + 10)) // row_h) + 1
    if max_rows_fit < 1:
        max_rows_fit = 1

    if not rows:
        c.setFont(FONT_MAIN, 9)
        c.setFillColor(COLOR_TEXT_SUB)
        c.drawString(x + pad, ycur, "None.")
        return

    show_rows = rows[:max_rows_fit]
    hidden = len(rows) - len(show_rows)

    c.setFont(FONT_MAIN, 8)
    for ch, rms, zz in show_rows:
        absz = abs(zz) if np.isfinite(zz) else 0.0
        lvl, colr = z_level_color(absz)

        cx = x + pad
        c.setFillColor(colors.black)
        c.drawString(cx, ycur, f"{int(ch)}")
        cx += (w - 2 * pad) * col_fracs[0]

        c.drawString(cx, ycur, f"{safe_float(rms):.6g}")
        cx += (w - 2 * pad) * col_fracs[1]

        c.drawString(cx, ycur, f"{safe_float(zz):+.3f}")
        cx += (w - 2 * pad) * col_fracs[2]

        c.setFillColor(colr if lvl != "NORMAL" else COLOR_NORMAL)
        c.drawString(cx, ycur, lvl)

        ycur -= row_h
        if ycur < y + 10:
            break

    if hidden > 0:
        c.setFont(FONT_MAIN, 8)
        c.setFillColor(COLOR_TEXT_SUB)
        c.drawRightString(x + w - pad, y + 8, f"+{hidden} more")


# ==========================================================
# 4) Overview 页数据与绘制
# ==========================================================

def compute_group_overview(df_g: pd.DataFrame, configs: list[str]):
    """
    对每个 channel，跨所有 config 找最大 |z|，并记录达到该最大值的最坏配置（QC_05_XX）
    返回：
      rows_by_channel: list of dict {channel, max_abs_z, level, worst_cfg}
      counts: dict level->count
    """
    channels = sorted(df_g["channel"].dropna().astype(int).unique().tolist())
    max_abs = {ch: -1.0 for ch in channels}
    worst_cfg = {ch: "" for ch in channels}

    for col in configs:
        g = df_g[["channel", col]].copy()
        g[col] = pd.to_numeric(g[col], errors="coerce")
        g = g.sort_values("channel")
        rms = g[col].to_numpy(dtype=float)
        ch  = g["channel"].to_numpy(dtype=int)

        mu, sigma = robust_center_scale(rms)
        z = (rms - mu) / sigma
        absz = np.abs(z)

        for i in range(len(ch)):
            if not np.isfinite(absz[i]):
                continue
            if absz[i] > max_abs[ch[i]]:
                max_abs[ch[i]] = float(absz[i])
                worst_cfg[ch[i]] = qc_short(col)

    counts = {"RED": 0, "ORANGE": 0, "GREEN": 0, "NORMAL": 0}
    rows = []
    for ch in channels:
        v = max_abs[ch]
        if v < 0 or (not np.isfinite(v)):
            lvl = "NORMAL"
            v = np.nan
        else:
            lvl, _ = z_level_color(v)
        counts[lvl] += 1
        rows.append({
            "channel": ch,
            "max_abs_z": v,
            "level": lvl,
            "worst_cfg": worst_cfg[ch] if worst_cfg[ch] else "-"
        })

    # Overview 按 channel 升序展示（更符合清单阅读）
    rows.sort(key=lambda r: r["channel"])
    return rows, counts

def draw_overview_page(c, W, H, margin, group_name, overview_rows, counts, configs, rms_range, page_label):
    # header/footer
    draw_page_header_footer(
        c, W, H, margin,
        group_name=group_name,
        config_name="",
        page_label=page_label,
        rms_range=rms_range
    )

    # content area bounds
    header_line_y = H - margin - 0.48 * inch
    footer_line_y = margin - 0.28 * inch + 22
    content_top = header_line_y - 10
    content_bottom = footer_line_y + 10
    content_h = content_top - content_bottom

    # stats boxes
    box_h = 0.52 * inch
    box_gap = 10
    box_w = (W - 2 * margin - 3 * box_gap) / 4
    y_stats = content_top - box_h

    def stat_box(ix, title, val, col):
        x0 = margin + ix * (box_w + box_gap)
        draw_box(c, x0, y_stats, box_w, box_h, stroke_color=COLOR_BORDER)
        c.setFont(FONT_BOLD, 9)
        c.setFillColor(col)
        c.drawString(x0 + 8, y_stats + box_h - 16, title)
        c.setFont(FONT_BOLD, 18)
        c.drawString(x0 + 10, y_stats + 10, str(val))
        c.setFillColor(colors.black)

    stat_box(0, "RED (≥5σ)", counts.get("RED", 0), colors.red)
    stat_box(1, "ORANGE (≥4σ)", counts.get("ORANGE", 0), colors.orange)
    stat_box(2, "GREEN (≥3σ)", counts.get("GREEN", 0), colors.green)
    stat_box(3, "NORMAL (<3σ)", counts.get("NORMAL", 0), COLOR_NORMAL)

    c.setFont(FONT_MAIN, 9)
    c.setFillColor(COLOR_TEXT_SUB)
    c.drawString(margin, y_stats - 16, f"Total configs: {len(configs)}. Each row: channel, max|z|, level, worst config.")

    # two-column list box
    col_gap = 16
    col_w = (W - 2 * margin - col_gap) / 2
    list_top = y_stats - 26
    list_bottom = content_bottom
    list_h = list_top - list_bottom

    left_x = margin
    right_x = margin + col_w + col_gap

    draw_box(c, left_x,  list_bottom, col_w, list_h)
    draw_box(c, right_x, list_bottom, col_w, list_h)

    def draw_list_header(x0, y0):
        c.setFont(FONT_BOLD, 9)
        c.setFillColor(colors.black)
        c.drawString(x0 + 8, y0, "Ch")
        c.drawString(x0 + 50, y0, "max|z|")
        c.drawString(x0 + 110, y0, "Level")
        c.drawString(x0 + 170, y0, "Worst cfg")
        c.setStrokeColor(COLOR_BORDER)
        c.line(x0 + 8, y0 - 4, x0 + col_w - 8, y0 - 4)

    header_y = list_top - 14
    draw_list_header(left_x, header_y)
    draw_list_header(right_x, header_y)

    c.setFont(FONT_MAIN, 8)
    row_h = 12
    start_y = header_y - 16

    per_col = OVERVIEW_ROWS_PER_COL
    for i, r in enumerate(overview_rows):
        if i < per_col:
            x0 = left_x
            y0 = start_y - i * row_h
        else:
            j = i - per_col
            if j >= per_col:
                break
            x0 = right_x
            y0 = start_y - j * row_h

        v = r["max_abs_z"]
        vtxt = "NA" if (not np.isfinite(v)) else f"{v:.2f}"
        lvl = r["level"]
        _, colr = z_level_color(v if np.isfinite(v) else 0.0)

        c.setFillColor(colors.black)
        c.drawString(x0 + 8,  y0, f"{r['channel']:>3d}")
        c.drawString(x0 + 50, y0, vtxt)

        c.setFillColor(colr if lvl != "NORMAL" else COLOR_NORMAL)
        c.drawString(x0 + 110, y0, lvl)

        c.setFillColor(colors.black)
        c.drawString(x0 + 170, y0, r["worst_cfg"])

    c.showPage()


# ==========================================================
# 5) 生成 PDF（每组一个PDF）
# ==========================================================

def build_pdf(df: pd.DataFrame, group_name: str, out_pdf: str):
    pagesize = landscape(letter)
    W, H = pagesize
    margin = PAGE_MARGIN_INCH * inch

    c = canvas.Canvas(out_pdf, pagesize=pagesize)

    configs = [col for col in df.columns if str(col).startswith("QC_05_") and "Bandgap_RMS__" in str(col)]
    configs = sorted(configs, key=qc_index)

    df_g = df[df["group"] == group_name].copy()

    # RMS range: group-level consistent range (for hist + QQ)
    rms_min, rms_max = compute_group_rms_range(df_g, configs)
    rms_range = (rms_min, rms_max)

    # -------- Page 1: Overview --------
    overview_rows, counts = compute_group_overview(df_g, configs)
    draw_overview_page(
        c, W, H, margin,
        group_name=group_name,
        overview_rows=overview_rows,
        counts=counts,
        configs=configs,
        rms_range=rms_range,
        page_label="Overview"
    )

    # -------- Config pages --------
    total_pages_hint = str(1 + len(configs))  # overview + configs

    for page_i, col in enumerate(configs, 1):
        # data for this config
        g = df_g[["channel", col]].copy()
        g[col] = pd.to_numeric(g[col], errors="coerce")
        g = g.sort_values("channel")

        rms = g[col].to_numpy(dtype=float)
        ch  = g["channel"].to_numpy(dtype=int)

        mu, sigma = robust_center_scale(rms)
        z = (rms - mu) / sigma

        # flagged rows >=3σ
        ok = np.isfinite(z) & np.isfinite(rms)
        idx_ge3 = np.where(ok & (np.abs(z) >= GREEN_Z))[0]
        idx_ge3 = idx_ge3[np.argsort(-np.abs(z[idx_ge3]))]
        table_rows = [(int(ch[i]), float(rms[i]), float(z[i])) for i in idx_ge3]

        # summary lists >=4σ / >=5σ
        idx_ge5 = np.where(ok & (np.abs(z) >= RED_Z))[0]
        idx_ge4 = np.where(ok & (np.abs(z) >= ORANGE_Z))[0]
        idx_ge5 = idx_ge5[np.argsort(-np.abs(z[idx_ge5]))]
        idx_ge4 = idx_ge4[np.argsort(-np.abs(z[idx_ge4]))]
        ch_ge5 = [int(ch[i]) for i in idx_ge5]
        ch_ge4 = [int(ch[i]) for i in idx_ge4]

        # ---------- Layout (no overlap) ----------
        # header/footer region already reserved by draw_page_header_footer
        header_line_y = H - margin - 0.48 * inch
        footer_line_y = margin - 0.28 * inch + 22
        content_top = header_line_y - 12
        content_bottom = footer_line_y + 10
        content_h = content_top - content_bottom

        # blocks
        summary_h = 0.72 * inch
        charts_h  = 2.10 * inch
        z_h       = 1.85 * inch
        # table gets the rest
        y_cursor = content_top

        # header/footer
        page_label = f"Page {1 + page_i}"
        draw_page_header_footer(
            c, W, H, margin,
            group_name=group_name,
            config_name=str(col),
            page_label=page_label,
            rms_range=rms_range,
            total_pages_hint=total_pages_hint
        )

        # Summary full width
        y_cursor -= summary_h
        draw_summary_box(
            c,
            x=margin,
            y=y_cursor,
            w=W - 2 * margin,
            h=summary_h,
            ch_ge4=ch_ge4,
            ch_ge5=ch_ge5,
            max_show=SUMMARY_MAX_SHOW
        )

        y_cursor -= GAP

        # Two charts row (hist left, qq right)
        chart_w = (W - 2 * margin - GAP) / 2
        left_x = margin
        right_x = margin + chart_w + GAP
        y_cursor -= charts_h

        draw_hist_with_gauss(c, left_x,  y_cursor, chart_w, charts_h, rms, mu, sigma, rms_min, rms_max)
        draw_qq_plot(c,       right_x, y_cursor, chart_w, charts_h, rms, mu, sigma, rms_min, rms_max)

        y_cursor -= GAP

        # z vs channel full width
        y_cursor -= z_h
        draw_z_vs_channel(c, margin, y_cursor, W - 2 * margin, z_h, ch, z)

        y_cursor -= GAP

        # table uses remaining height
        table_y = content_bottom
        table_h = max(70, y_cursor - table_y)  # keep minimum height
        draw_flag_table(c, margin, table_y, W - 2 * margin, table_h, table_rows)

        c.showPage()

    c.save()


# ==========================================================
# 6) main
# ==========================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()

    if "channel" not in df.columns:
        raise KeyError("输入文件必须包含 channel 列")

    df["channel"] = pd.to_numeric(df["channel"], errors="coerce")
    df = df.dropna(subset=["channel"]).copy()
    df["channel"] = df["channel"].astype(int)

    df["group"] = df["channel"].apply(assign_group)

    pdf_A = os.path.join(OUT_DIR, "GroupA_Gaussian_Report.pdf")
    pdf_B = os.path.join(OUT_DIR, "GroupB_Gaussian_Report.pdf")

    build_pdf(df, "A", pdf_A)
    build_pdf(df, "B", pdf_B)

    print("Done ✅")
    print("A组报告:", pdf_A)
    print("B组报告:", pdf_B)

if __name__ == "__main__":
    main()



'''附件是我们根据以下需求描述写的代码，你觉得如何，可以帮我们优化每页的界面吗？给出全代码即可    版本 1：最推荐（结构化、稳定产出代码）

请你写一个单文件 Python 脚本，用于对 FEMB 单板 128 通道的 RMS（Bandgap_RMS）数据做 QA 报告并生成 PDF。要求如下：

输入数据

输入为 CSV 宽表（step1 输出），第一列为 channel（0~127），其余列为不同 configuration 的 RMS 数值列（列名包含 QC_05_XX 且包含 Bandgap_RMS__）。

每一列配置file:/C:/Users/lke/Desktop/CE_AI/CE_AI_step_021.py对 128 通道都有一个 RMS 值（可能有 NaN，需要鲁棒处理）。

分组

128 通道分为两组负载不同：

Group A：channel 0~15, 48~79, 112~127

Group B：其余通道

输出两个 PDF：GroupA_Gaussian_Report.pdf 和 GroupB_Gaussian_Report.pdf

核心统计（每个配置单独计算）

对每个 group、每个 configuration：

用 robust Gaussian 估计均值和尺度：mu=median，sigma=1.4826*MAD（若 MAD 退化则 fallback 到 std，再退化用 1.0）

对每个 channel 计算 robust z = (x - mu)/sigma

设定三道阈值并用于着色与告警：

3σ：GREEN

4σ：ORANGE

5σ：RED

报告输出（ReportLab 生成 PDF，不要 matplotlib）

每个 PDF 最前面增加 1 页总览页（overview）：

对每个 channel，跨所有 configuration 找最大 |z|（max|z|），并记录达到该最大值的“最坏配置”QC_05_XX

显示统计：RED / ORANGE / GREEN / NORMAL 的通道数

用两列列表展示（A/B 各 64 通道）：channel、max|z|、level、worst config

后续每个 configuration 占一页，页面排版必须不重叠，且坐标刻度要画出来：

左上增加 Summary 框：列出本页 |z|>=4σ 的 channel 列表和 |z|>=5σ 的 channel 列表（最多显示 N 个，超出显示 “+X more”）

左：RMS 直方图（density）+ Gaussian 拟合曲线 + 3/4/5σ 竖线

右：Q-Q 图（理论分位数 vs 样本分位数），坐标固定并画 y=x 参考线

下：z vs channel 散点图（画 3/4/5σ 横线、点按等级灰/绿/橙/红）

页面底部：表格列出本页 |z|>=3σ 的通道，按 |z| 降序，包含 channel、RMS、z、level

坐标范围必须参数化（脚本顶部集中配置）：

z 图固定 y 轴范围（默认 -6~6，可改）

RMS 轴支持两种模式：手动固定 X_MIN/X_MAX，或自动模式（组内全配置汇总后用 1%~99% 分位数加 padding 确定范围）

健壮性：

数据不足/全 NaN/手动范围不覆盖导致直方图空时不能崩溃，必须显示提示文本并继续生成报告

避免 reportlab 因 NaN 画图报错（必须对 hist/pdf 做 nan_to_num）

输出：

自动创建输出目录

打印输出 PDF 路径

请直接给出完整可运行的最终代码（一个 .py 文件），并把所有可调参数集中在文件顶部。'''