"""Monitoring coverage, finite element, added-mass and wind-spectrum figures."""

import json

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure

from .analysis import SENSORS, load_model


MODEL_FIGURES = frozenset({3, 4, 5, 6, 15, 16, 17, 18, 19})
BLUE = "#285f90"
ORANGE = "#bd7132"
GREEN = "#21855a"
RED = "#ac4e36"


def _grid(ax, axis="both"):
    ax.grid(axis=axis, alpha=.17)
    ax.set_axisbelow(True)


def _coverage(files, tr):
    coverage = pd.read_csv(files["coverage_daily.csv"], parse_dates=["date"])
    summary = json.loads(files["summary.json"].read_text(encoding="utf-8"))
    original = summary["coverage_source"] == "original time vectors"
    first, last = coverage.date.iloc[[0, -1]]
    dates = pd.date_range(first, last)
    labels = dates[(dates.day == 1) | (dates.day == 15) | (dates == last)]
    fig = Figure(figsize=(8.4, 2.9), layout="constrained")
    ax = fig.subplots()
    ax.bar(coverage.date, coverage.coverage_h, width=.86, color="#316a92", zorder=3)
    ax.axhline(24, color="#555555", lw=.8, ls=(0, (4, 3)),
               label=tr("Full-day coverage: 24 h", "全天覆盖 24 h"))
    ax.set(xlim=(first - pd.Timedelta(days=1), last + pd.Timedelta(hours=18)),
           ylim=(0, 26), yticks=[0, 6, 12, 18, 24], xticks=labels,
           xlabel=tr(f"Date ({first.year})", f"日期（{first.year}年）"),
           ylabel=tr("Raw-record coverage / h", "原始记录覆盖时长 / h") if original
           else tr("Public-index coverage / h", "公开日历索引覆盖时长 / h"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    if not original:
        ax.set_title(tr("Coverage from the public calendar index", "根据公开日历索引统计覆盖时长"),
                     loc="left", fontsize=10)
    _grid(ax, "y")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.005),
              borderaxespad=0, fontsize=10)
    fig.airmem_data_files = ()
    return fig


def _geometry(tr):
    xyz, triangles, cables, _, normals = load_model()
    local = xyz - (xyz.min(axis=0) + xyz.max(axis=0)) / 2
    light = np.array([-.3, -.5, .8])
    light /= np.linalg.norm(light)
    shade = np.clip(.76 + .20 * (normals @ light), .55, .98)
    faces = 1 - (1 - np.array([.42, .64, .78])) * shade[:, None]
    azimuth, elevation = np.deg2rad([-65, 25])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    up = np.array([-np.sin(elevation) * np.cos(azimuth),
                   -np.sin(elevation) * np.sin(azimuth), np.cos(elevation)])
    oblique = np.column_stack([local @ right, local @ up])
    depth = local @ np.cross(right, up)

    fig = Figure(figsize=(8.4, 6.65))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=.16,
                           top=.94, bottom=.045, left=.04, right=.96)
    a, b = [fig.add_subplot(gs) for gs in grid]
    order = np.argsort(depth[triangles].mean(axis=1))
    a.add_collection(PolyCollection(oblique[triangles][order], facecolors=faces[order],
                                    edgecolors="#5f8298", linewidths=.065))
    plan = local[:, :2]
    order = np.argsort(local[triangles, 2].mean(axis=1))
    b.add_collection(PolyCollection(plan[triangles][order], facecolors="#dbe7ee",
                                    edgecolors="#afc2cf", linewidths=.055))
    b.add_collection(LineCollection(plan[cables], colors="#6f8fa4", linewidths=.12))
    a.set_title(tr("(a) Complete model in oblique view", "(a) 完整模型斜视图"), pad=1)
    b.set_title(tr("(b) Complete plan view and sensor numbering",
                   "(b) 完整模型俯视图与测点编号"), pad=1)
    a_offsets = [(-3, 7), (-4, -13), (-2, 8), (-2, 8), (-2, 9), (-1, -14),
                 (-2, 8), (-1, 9), (-1, -14), (-5, 9), (2, 8), (2, -14)]
    b_offsets = [(0, y) for y in (7, -14, 8, 7, 8, -14, 7, 8, -14, 8, 7, -14)]
    for ax, coords, offsets in [(a, oblique, a_offsets), (b, plan, b_offsets)]:
        lo, hi = coords.min(axis=0), coords.max(axis=0)
        dx, dy = hi - lo
        ax.set(xlim=(lo[0] - .045 * dx, hi[0] + .045 * dx),
               ylim=(lo[1] - .15 * dy, hi[1] + .16 * dy), aspect="equal")
        ax.axis("off")
        ax.scatter(*coords[SENSORS].T, s=29, color="#f9d547", edgecolors="#473b10",
                   linewidths=.7, zorder=5)
        for i, (point, offset) in enumerate(zip(coords[SENSORS], offsets), 1):
            ax.annotate(str(i), point, xytext=offset, textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, zorder=6)
    fig.airmem_data_files = ()
    return fig


def _frequency_spacing(model, out, tr):
    included = model[model.Bare_Hz.between(0, 5)]
    modes = included.Mode.to_numpy()
    frequency = included.Bare_Hz.to_numpy()
    gaps = np.diff(frequency)
    median, mean = np.median(gaps), gaps.mean()
    imax, imin = np.argmax(gaps), np.argmin(gaps)
    fig = Figure(figsize=(12, 4.65), layout="constrained")
    a, b = fig.subplots(1, 2)
    a.plot(modes, frequency, ".", ms=3.5, color="#2e6fb7", alpha=.75)
    a.axhline(5, color="#999999", lw=.8, ls=":")
    a.text(modes[-1], 5.03, "5 Hz", ha="right", fontsize=9, color="#666666")
    cluster = frequency[3:6]
    cluster_text = " / ".join(f"{value:.4f}" for value in cluster)
    cluster_gap = np.diff(cluster).max()
    a.annotate(tr(f"Dense cluster, modes 4–6\n{cluster_text} Hz\n"
                  f"Max. gap {cluster_gap:.4f} Hz",
                  f"第4–6阶极密簇\n{cluster_text} Hz\n最大间隔 {cluster_gap:.4f} Hz"),
               (modes[4], frequency[4]), xytext=(.29, .21), textcoords="axes fraction",
               fontsize=9, color="#8c2a22", arrowprops={"arrowstyle": "->", "color": "#8c2a22"},
               bbox={"boxstyle": "round,pad=0.3", "fc": "#fdf1ef", "ec": "#e0a79f"})
    gap_modes = f"{modes[imax]}–{modes[imax + 1]}"
    a.annotate(tr(f"Largest gap {gaps[imax]:.4f} Hz\n(modes {gap_modes})",
                  f"最大间隙 {gaps[imax]:.4f} Hz\n（第{gap_modes}阶）"),
               (modes[imax:imax + 2].mean(), frequency[imax:imax + 2].mean()),
               xytext=(.16, .065), textcoords="axes fraction", fontsize=9, color="#14622f",
               arrowprops={"arrowstyle": "->", "color": "#14622f"},
               bbox={"boxstyle": "round,pad=0.3", "fc": "#f1f9f4", "ec": "#8fd0a8"})
    a.set(xlabel=tr("Mode order", "模态阶次"), ylabel=tr("Frequency / Hz", "频率 / Hz"),
          title=tr(f"(a) Modal-library frequency by order\n{len(modes)} modes in 0–5 Hz",
                   f"(a) 模态库频率–阶次分布\n0–5 Hz 内共 {len(modes)} 阶"))

    b.hist(gaps, bins=np.arange(0, .021, .0005), color="#4a7ebb", edgecolor="white", lw=.4)
    b.axvline(median, color="#c0392b", ls="--", lw=1.3)
    b.axvline(mean, color="#b96a0e", ls="-.", lw=1.3)
    ymax = b.get_ylim()[1]
    b.text(median + .0006, ymax * .97, tr(f"Median {median:.5f} Hz", f"中位 {median:.5f} Hz"),
           color="#c0392b", fontsize=9, va="top",
           bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    b.text(mean + .0006, ymax * .80, tr(f"Mean {mean:.5f} Hz", f"平均 {mean:.5f} Hz"),
           color="#b96a0e", fontsize=9, va="top")
    gap_modes = f"{modes[imin]}–{modes[imin + 1]}"
    b.annotate(tr(f"Smallest gap {gaps[imin]:.2e} Hz\n(modes {gap_modes})",
                  f"最小间隔 {gaps[imin]:.2e} Hz\n（第{gap_modes}阶）"),
               (gaps[imin], ymax * .30), xytext=(.006, ymax * .43), fontsize=9,
               arrowprops={"arrowstyle": "->", "color": "#555555"},
               bbox={"boxstyle": "round,pad=0.3", "fc": "#f4f6f8", "ec": "#cccccc"})
    fractions = f"{np.mean(gaps < .01):.1%} < 0.01 Hz, {np.mean(gaps < .005):.1%} < 0.005 Hz"
    b.set(xlabel=tr("Adjacent-mode frequency spacing / Hz", "相邻阶频率间隔 / Hz"),
          ylabel=tr("Count", "个数"), xlim=(0, .02),
          title=tr(f"(b) Adjacent-mode spacing ({len(gaps)} gaps)\n{fractions}",
                   f"(b) 相邻阶频率间隔分布（{len(gaps)} 个间隔）\n{fractions}"))
    _grid(a)
    _grid(b, "y")
    filename = "figure05_mode_spacing.csv"
    pd.DataFrame({"Mode": modes, "Bare_Hz": frequency,
                  "SpacingToNextMode_Hz": np.r_[gaps, np.nan]}).to_csv(out / filename, index=False)
    fig.airmem_data_files = (filename,)
    return fig


def _mode_shapes(number, files, model, out, tr):
    xyz, triangles, cables, area, normals = load_model()
    with np.load(files["modes600.npz"], allow_pickle=False) as modes:
        shapes = modes["U"][:6 if number == 6 else 1]
    plan_mesh = xyz[triangles, :2]
    element = np.arange(1, len(triangles) + 1)
    names = []
    if number == 6:
        fig = Figure(figsize=(10.2, 4.1), layout="constrained")
        axes = fig.subplots(2, 3).flatten()
        for i, (ax, shape) in enumerate(zip(axes, shapes)):
            signed = np.einsum("ij,ij->i", shape[triangles].mean(axis=1), normals)
            scaled = signed / np.abs(signed).max()
            poly = PolyCollection(plan_mesh, array=scaled, cmap="RdBu_r",
                                  edgecolors="none", antialiaseds=False, clim=(-1, 1))
            ax.add_collection(poly)
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.axis("off")
            freq = model.Bare_Hz.iloc[i]
            ax.set_title(tr(f"Mode {i + 1}, {freq:.4f} Hz", f"第{i + 1}阶，{freq:.4f} Hz"))
            filename = f"figure06_mode{i + 1}_data.csv"
            pd.DataFrame({"Element": element, "SignedNormal": scaled}).to_csv(out / filename, index=False)
            names.append(filename)
        fig.colorbar(poly, ax=axes.tolist(), shrink=.85,
                     label=tr("Normalized signed normal displacement", "归一化带符号法向位移"))
    else:
        signed = np.einsum("ij,ij->i", shapes[0].astype(float)[triangles].mean(axis=1), normals)
        weighted_sum = np.dot(area, signed)
        beta = abs(weighted_sum) / np.dot(area, np.abs(signed))
        # Align the color sign with the net volume change.
        net_aligned = signed if weighted_sum >= 0 else -signed
        net_area = area[net_aligned > 0].sum() / area.sum()
        opposite_area = area[net_aligned < 0].sum() / area.sum()
        vabs = np.percentile(np.abs(net_aligned), 99)
        fig = Figure(figsize=(12, 5.3))
        ax = fig.add_axes([.025, .08, .86, .79])
        poly = PolyCollection(plan_mesh, array=net_aligned, cmap="RdBu_r",
                              clim=(-vabs, vabs), edgecolors="none", antialiaseds=False)
        ax.add_collection(poly)
        ax.add_collection(LineCollection(xyz[cables, :2], colors=(.25, .25, .25, .23), linewidths=.14))
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        ax.set(xlim=(lo[0] - 6, hi[0] + 6), ylim=(lo[1] - 8, hi[1] + 8), aspect="equal")
        ax.axis("off")
        freq = model.Bare_Hz.iloc[0]
        formula = r"$\beta_1 = |\sum A w|/\sum A |w|$"
        fig.suptitle(
            tr(f"Mode 1 ({freq:.4f} Hz), signed normal displacement in plan view",
               f"第1阶（{freq:.4f} Hz）膜面带符号法向位移分布（俯视）"),
            y=.94, fontsize=11)
        fig.text(.44, .89, f"{formula} = {beta:.4f}", ha="right", va="center", fontsize=10)
        fig.text(.46, .89,
                 tr(f"Net direction {net_area:.1%} (red), opposite {opposite_area:.1%} (blue)",
                    f"净向面积 {net_area:.1%}（红），反相面积 {opposite_area:.1%}（蓝）"),
                 ha="left", va="center", fontsize=10)
        fig.colorbar(poly, ax=ax, fraction=.025, pad=.015, aspect=32,
                     label=tr("Signed normal displacement (red = net direction)",
                              "带符号法向位移（净向为红）"))
        filename = "figure16_mode1_data.csv"
        pd.DataFrame({"Element": element, "SignedNormal": signed / np.abs(signed).max(),
                      "NetAlignedSignedDisplacement": net_aligned, "ElementArea_m2": area}).to_csv(
                          out / filename, index=False)
        names.append(filename)
    fig.airmem_data_files = tuple(names)
    return fig


def _added_mass(files, model, out, tr):
    summary = json.loads(files["summary.json"].read_text(encoding="utf-8"))
    mass = summary["mass"]
    f0 = summary["selected"]["MedianPeakFreq_Hz"]
    ma, beta_ma, classic_ma = (mass[key] for key in ("ma", "beta_ma", "classic_ma"))
    bare = model.Bare_Hz.iloc[0]

    def calculate(values):
        return bare / np.sqrt(1 + np.asarray(values) * mass["mu1"])

    values = np.unique(np.r_[np.linspace(0, 3, 250), np.linspace(3, 100, 750)])
    fig = Figure(figsize=(8.8, 5.7))
    a = fig.add_axes([.11, .13, .86, .82])
    a.plot(values, calculate(values), color=BLUE, lw=1.7)
    a.axhline(f0, color=ORANGE, ls="--", lw=1.1,
              label=tr(f"Measured median {f0:.3f} Hz", f"实测基频中位数 {f0:.3f} Hz"))
    a.scatter(ma, calculate(ma), s=48, color=ORANGE, zorder=4,
              label=tr(f"Calibrated value {ma:.3f} kg/m²", f"反演值 {ma:.3f} kg/m²"))
    a.scatter(beta_ma, calculate(beta_ma), s=42, marker="s", color=GREEN, zorder=4,
              label=tr("β-reduced scale reference", "β折减量级参照"))
    a.scatter(classic_ma, calculate(classic_ma), s=70, marker="x", color=RED, lw=1.5, zorder=4,
              label=tr("Unreduced classical value", "未折减经典取值"))
    a.set(xlim=(0, 100), ylim=(.10, .68),
          xlabel=tr("Equivalent areal added mass / kg m⁻²", "等效附加面质量 / kg m⁻²"),
          ylabel=tr("Calculated first-mode frequency / Hz", "第1阶计算频率 / Hz"))
    a.legend(loc="upper left", bbox_to_anchor=(.15, .93), fontsize=9,
             frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    _grid(a)
    inset = a.inset_axes([.55, .43, .42, .51])
    zoom = np.linspace(0, 2.5, 300)
    inset.plot(zoom, calculate(zoom), color=BLUE, lw=1.5)
    inset.axhline(f0, color=ORANGE, ls="--", lw=1)
    inset.scatter(ma, calculate(ma), s=38, color=ORANGE, zorder=4)
    inset.scatter(beta_ma, calculate(beta_ma), s=30, marker="s", color=GREEN, zorder=4)
    inset.set(xlim=(0, 2.5), ylim=(.49, .65), xticks=[0, 1, 2], yticks=[.50, .55, .60, .65])
    inset.set_title(tr("Zoom of the low-mass range", "低面质量范围放大"), fontsize=10)
    inset.set_xlabel(r"$m_{\mathrm{a}}$ / kg m$^{-2}$", fontsize=9)
    inset.set_ylabel(r"$f_1$ / Hz", fontsize=9)
    inset.tick_params(labelsize=9)
    for label in inset.get_yticklabels():
        label.set_backgroundcolor("white")
    _grid(inset)
    filename = "figure15_curve.csv"
    pd.DataFrame({"AddedMass": values, "Frequency_Hz": calculate(values)}).to_csv(out / filename, index=False)
    fig.airmem_data_files = (filename,)
    return fig


def _frequency_comparison(files, model, tr):
    comparison = pd.read_csv(files["frequency_comparison.csv"])
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    a, b = fig.subplots(1, 2)
    for y, values, color in [(0, model.Bare_Hz, ORANGE), (1, model.Corrected_Hz, BLUE),
                             (2, comparison.Measured, GREEN)]:
        a.vlines(values[values.between(.48, 1.38)], y - .18, y + .18, color=color)
    a.set_yticks([0, 1, 2], [tr("Bare FE", "裸模型"),
                             tr("Added-mass corrected", "附加质量修正"),
                             tr("Uniform-group medians", "统一分组实测中位数")])
    a.set(xlim=(.48, 1.38), ylim=(-.45, 2.45), xlabel=tr("Frequency / Hz", "频率 / Hz"),
          title=tr("(a) Frequency locations", "(a) 频率位置"))
    x = np.arange(len(comparison))
    b.axhspan(-3, 3, color="#eeeeee", zorder=0)
    b.bar(x - .18, comparison.BeforeError, .36, color=ORANGE, label=tr("Before", "修正前"))
    b.bar(x + .18, comparison.AfterError, .36, color=BLUE, label=tr("After", "修正后"))
    b.set_xticks(x, [f"{value:.3f}" for value in comparison.Measured], rotation=65,
                 ha="right", fontsize=9)
    b.set(xlabel=tr("Median group frequency / Hz", "组内频率中位数 / Hz"),
          ylabel=tr("Nearest-frequency deviation / %", "最近计算频率的偏差 / %"),
          title=tr("(b) Same nearest-frequency rule in each library",
                   "(b) 两个库分别采用相同最近频率规则"))
    b.legend(frameon=False, fontsize=10)
    _grid(a)
    _grid(b)
    fig.airmem_data_files = ()
    return fig


def _median_psd(files, out, tr):
    with np.load(files["spectra_vectors.npz"], allow_pickle=False) as spectra:
        frequency, psd, wind = spectra["freq"], spectra["PSD"], spectra["WindMean_mps"]
    masks = [(wind >= 3) & (wind < 7), wind >= 7, wind >= 6]
    if any(not m.any() for m in masks):
        raise ValueError("Figure 18 requires windows in each manuscript wind-speed range.")
    medians = [np.median(psd[mask], axis=0) for mask in masks]
    fig = Figure(figsize=(8.8, 5.7))
    a = fig.add_axes([.11, .13, .86, .82])
    inset = a.inset_axes([.45, .64, .52, .31])
    for values, color, label in zip(medians, (BLUE, ORANGE, GREEN), ("3–7 m/s", "≥7 m/s", "≥6 m/s")):
        a.plot(frequency, values, color=color, lw=1.2, label=label)
        inset.plot(frequency, values, color=color, lw=1.1)
    band = (frequency >= .1) & (frequency <= 5)
    low_band = band & (frequency <= 1.6)
    a.set(xlim=(.1, 5), ylim=(0, 1.9 * max(values[band].max() for values in medians)),
          xlabel=tr("Frequency / Hz", "频率 / Hz"),
          ylabel=tr("Median PSD (record-unit²/Hz)", "PSD中位数（记录单位²/Hz）"))
    a.legend(loc="upper left", frameon=False, fontsize=11)
    inset.set(xlim=(.1, 1.6), ylim=(0, 1.08 * max(values[low_band].max() for values in medians)))
    inset.set_title(tr("Low-frequency zoom 0.1–1.6 Hz", "低频范围放大 0.1–1.6 Hz"), fontsize=10)
    inset.set_xlabel(tr("Frequency / Hz", "频率 / Hz"), fontsize=9)
    inset.set_ylabel(tr("Median PSD", "PSD中位数"), fontsize=9)
    inset.tick_params(labelsize=9)
    for ax in (a, inset):
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        _grid(ax)
    inset.yaxis.get_offset_text().set_fontsize(8)
    filename = "figure18_median_psd.csv"
    pd.DataFrame(dict(zip(("Frequency_Hz", "PSD_3to7", "PSD_ge7", "PSD_ge6"),
                          (frequency, *medians)))).to_csv(out / filename, index=False)
    fig.airmem_data_files = (filename,)
    return fig


def _variance_fractions(files, out, tr):
    with np.load(files["energy.npz"], allow_pickle=False) as energy:
        centers, shares = energy["centers"], energy["shares"]
    with np.load(files["spectra_vectors.npz"], allow_pickle=False) as spectra:
        wind = spectra["WindMean_mps"]
    if not np.any(wind >= 7):
        raise ValueError("Figure 19 requires windows with mean wind speed at least 7 m/s.")
    fig = Figure(figsize=(10, 3.7), layout="constrained")
    axes = fig.subplots(1, 2)
    rows = []
    for ax, values, key, title in [
        (axes[0], shares, "all", tr("(a) All analysis windows", "(a) 全部分析窗口")),
        (axes[1], shares[wind >= 7], "ge7", tr("(b) Windows ≥7 m/s", "(b) ≥7 m/s分析窗口")),
    ]:
        medians = np.median(values, axis=0)
        order = np.argsort(-medians, kind="stable")
        top = order[:10]
        colors = np.where(np.isclose(centers[top], .55, atol=1e-8, rtol=0), ORANGE, BLUE)
        ax.bar(np.arange(len(top)), medians[top], color=colors)
        ax.set_xticks(np.arange(len(top)), [f"{centers[i]:.3f}" for i in top],
                      rotation=50, ha="right")
        ax.set(xlabel=tr("Fixed neighborhood center / Hz", "固定邻域中心 / Hz"),
               ylabel=tr("Median in-band variance fraction / %", "分析频带内方差占比中位数 / %"),
               title=title)
        _grid(ax)
        rows.append(pd.DataFrame({"WindSet": key, "WindowCount": len(values),
                                  "Rank": np.arange(1, len(order) + 1), "Center_Hz": centers[order],
                                  "MedianVarianceFraction_percent": medians[order]}))
    filename = "figure19_variance_ranking.csv"
    pd.concat(rows, ignore_index=True).to_csv(out / filename, index=False)
    fig.airmem_data_files = (filename,)
    return fig


def build_model_figure(number, out, run, files, language):
    """Draw the requested figure with the completed run's verified inputs."""
    def tr(en, cn):
        return cn if language == "cn" else en

    if number == 3:
        return _coverage(files, tr)
    if number == 4:
        return _geometry(tr)
    if number == 18:
        return _median_psd(files, out, tr)
    if number == 19:
        return _variance_fractions(files, out, tr)
    model = pd.read_csv(files["model_mass.csv"])
    if number == 5:
        return _frequency_spacing(model, out, tr)
    if number in (6, 16):
        return _mode_shapes(number, files, model, out, tr)
    if number == 15:
        return _added_mass(files, model, out, tr)
    if number == 17:
        return _frequency_comparison(files, model, tr)
    raise ValueError(f"Unsupported model figure: {number}")
