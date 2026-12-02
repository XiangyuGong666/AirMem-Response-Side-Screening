"""Manuscript damping figures drawn from verified monitoring inputs and run tables."""

import h5py
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, MultipleLocator, ScalarFormatter
from scipy.signal import get_window

from .analysis import ACC, monitoring_window, peak_csd
from .damping import _leading_csd_curves, estimate_rdt_window


BLUE = '#285f90'
ORANGE = '#bc7132'
GRAY = '#666666'
LIGHT = '#b7c1cb'


def _example(out, run, files, tr):
    window_id = 30087
    groups = pd.read_csv(files['groups.csv'])
    f0 = float(groups.loc[groups.SelectedFundamental, 'MedianPeakFreq_Hz'].iloc[0])
    damping = pd.read_csv(files['damping_windows.csv'])
    member = damping.loc[damping.WindowID == window_id]
    if member.empty:
        raise ValueError(f'Example window {window_id} is absent from the selected group in this run.')
    events = pd.read_csv(files['peak_events.csv'])
    peak = events.loc[(events.WindowID == window_id) & (events.PeakID == member.PeakID.iloc[0])].iloc[0]
    analysis = run['config']
    settings = run['damping_config']
    samples = analysis['window_samples']
    fs = analysis['sampling_hz']
    with h5py.File(files[ACC]) as file:
        acceleration = monitoring_window(file['analyacc_downsample'], window_id, samples)
    fft = np.fft.rfft(acceleration * get_window('hann', samples), axis=1)
    native_freq = np.fft.rfftfreq(samples, 1 / fs)
    _, mode_vector = peak_csd(fft, native_freq, peak.MeasFreq_Hz, analysis['csd_halfwidth_hz'])
    rdt = estimate_rdt_window(acceleration, f0, mode_vector, fs, settings, True, return_curve=True)
    if '_curve' not in rdt:
        raise ValueError(f'Window {window_id} did not produce an RDT curve: {rdt["FailureReason"]}')

    nfft = samples * int(settings['zero_padding_factor'])
    frequency, singular_value, _ = _leading_csd_curves(acceleration, fs, samples, nfft)
    fraction = settings['local_band_fraction']
    local = (frequency >= f0 * (1 - fraction)) & (frequency <= f0 * (1 + fraction))
    frequency = frequency[local]
    singular_value = singular_value[local]
    time, curve, envelope = rdt['_times'], rdt['_curve'], rdt['_fit_line']
    peaks = rdt['_fit_peaks']

    fig = Figure(figsize=(10, 3.35), layout='constrained')
    left, right = fig.subplots(1, 2)
    left.plot(time, curve, color=BLUE, label=tr('RD signature', '随机减量曲线'))
    left.plot(time, envelope, '--', color=ORANGE, label=tr('Fitted envelope', '拟合包络'))
    left.plot(time[peaks], curve[peaks], 'o', color=ORANGE, markersize=5)
    left.set(xlabel=tr('Time / s', '时间 / s'),
             ylabel=tr('Normalized response', '归一化响应'),
             title=f'RDT: {rdt["DampingRatio"] * 100:.2f}%')
    left.xaxis.set_major_locator(MultipleLocator(2))
    left.legend(frameon=False, loc='lower right', fontsize=9)

    right.plot(frequency, singular_value, color=BLUE)
    right.set(xlabel=tr('Frequency / Hz', '频率 / Hz'),
              ylabel=tr('First singular value (relative units)', '第一奇异值（相对单位）'),
              title=tr(f'EFDD; window {window_id}', f'EFDD；窗口 {window_id}'))
    right.xaxis.set_major_locator(MultipleLocator(.05))
    right.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    pd.DataFrame(dict(Time_s=time, RD=curve, EnvelopeFit=envelope)).to_csv(
        out / 'figure20_rd_data.csv', index=False)
    pd.DataFrame(dict(Frequency_Hz=frequency, FirstSingularValue=singular_value)).to_csv(
        out / 'figure20_efdd_spectrum.csv', index=False)
    return fig


def _distributions(damping, tr):
    fig = Figure(figsize=(11, 4.4), layout='constrained')
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    methods = [('EFDD', 'EFDD', BLUE), ('RDT', tr('RDT', '随机减量法'), ORANGE)]
    passing = [damping.loc[damping[name + '_gate'], name].to_numpy() * 100 for name, _, _ in methods]
    all_passing = np.concatenate(passing)
    upper = max(6.2, np.ceil(all_passing.max(initial=0) * 5) / 5)
    edges = np.arange(0, upper + .1, .2)

    for ax, values, (_, label, color), panel in zip(axes, passing, methods, ('(a)', '(b)')):
        if values.size:
            q25, median, q75 = np.percentile(values, [25, 50, 75])
            ax.axvspan(q25, q75, color=color, alpha=.10)
            ax.hist(values, bins=edges, weights=np.full(values.size, 100 / values.size),
                    color=color, alpha=.8, edgecolor='white', linewidth=.5)
            ax.axvline(median, color=color, linestyle='--', linewidth=1.6,
                       label=tr(f'Median {median:.3f}%', f'中位数 {median:.3f}%'))
            ax.legend(frameon=False, loc='upper right')
        ax.set(xlabel=tr('Damping ratio / %', '阻尼比 / %'),
               ylabel=tr('Passing-window fraction / %', '通过样本比例 / %'),
               title=f'{panel} {label}  n = {values.size}')
        ax.tick_params(axis='y', labelleft=True)
        ax.grid(axis='y', alpha=.18)
    axes[0].set(xlim=(0, upper), ylim=(0, max(40, axes[0].get_ylim()[1])))
    axes[0].xaxis.set_major_locator(MultipleLocator(1))
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    return fig


def _wind_bins(bins, tr):
    fig = Figure(figsize=(10, 6.4), layout='constrained')
    medians, counts = fig.subplots(2, 1, sharex=True, height_ratios=(1.2, 1))
    x = np.arange(len(bins))
    labels = [f'{low:g}–{high:g}' if np.isfinite(high) else f'≥{low:g}'
              for low, high in zip(bins.low, bins.high)]
    methods = [('EFDD', -.13, BLUE, 'o', 'EFDD'),
               ('RDT', .13, ORANGE, 's', tr('RDT', '随机减量法'))]
    for name, offset, color, marker, label in methods:
        mid = bins[name + '_median'].to_numpy()
        lower = mid - bins[name + '_q25'].to_numpy()
        upper = bins[name + '_q75'].to_numpy() - mid
        medians.errorbar(x + offset, mid, yerr=np.maximum(0, [lower, upper]),
                         fmt=marker, color=color, capsize=5, linewidth=1.5, label=label)
    medians.set(title=tr('(a) Medians and interquartile ranges', '(a) 中位数及四分位范围'),
                ylabel=tr('Damping ratio / %', '阻尼比 / %'),
                ylim=(min(.1, medians.get_ylim()[0]), max(1.45, medians.get_ylim()[1])))
    if medians.get_ylim() == (.1, 1.45):
        medians.yaxis.set_major_locator(MultipleLocator(.25))
        medians.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    medians.legend(frameon=False, ncol=2, loc='upper right')
    if bins.RDT_n.iloc[-1] == 1:
        medians.annotate('n = 1', (x[-1] + .13, bins.RDT_median.iloc[-1]),
                         xytext=(-27, 30), textcoords='offset points', color=GRAY,
                         arrowprops=dict(arrowstyle='-', color=GRAY, linewidth=.8))

    bars = [(-.25, 'fundamental_windows', LIGHT, tr('Fundamental-group windows', '基频出现窗口')),
            (0, 'EFDD_n', BLUE, tr('EFDD passing', 'EFDD通过')),
            (.25, 'RDT_n', ORANGE, tr('RDT passing', '随机减量通过'))]
    for offset, column, color, label in bars:
        values = bins[column].to_numpy()
        counts.bar(x + offset, values, width=.22, color=color, label=label)
        for position, value in zip(x + offset, values):
            if value:
                counts.annotate(f'{value}', (position, value), xytext=(0, 3),
                                textcoords='offset points', ha='center', va='bottom',
                                fontsize=9, color=GRAY)
    counts.set(yscale='log', ylim=(.7, max(1500, bins.fundamental_windows.max() * 2.5)),
               xlabel=tr('Window-mean wind speed / (m/s)', '窗口平均风速 / (m/s)'),
               ylabel=tr('Window count (log scale)', '窗口数（对数坐标）'),
               title=tr('(b) Window counts in each wind-speed bin', '(b) 各风速档的窗口数'))
    counts.set_xticks(x, labels)
    counts.yaxis.set_major_formatter(ScalarFormatter())
    counts.legend(frameon=False, loc='upper right', fontsize=9)
    for ax in (medians, counts):
        ax.grid(axis='y', alpha=.18)
    return fig


def _paired(out, damping, tr):
    paired = damping.loc[damping.EFDD_gate & damping.RDT_gate]
    ev = paired.EFDD.to_numpy() * 100
    rv = paired.RDT.to_numpy() * 100
    maximum = max(6.2, ev.max(initial=0) * 1.02, rv.max(initial=0) * 1.02)
    fig = Figure(figsize=(11, 4.5), layout='constrained')
    pairs, cdf = fig.subplots(1, 2, sharex=True)
    pairs.scatter(ev, rv, s=14, color=BLUE, alpha=.48, edgecolors='none')
    pairs.plot([0, maximum], [0, maximum], '--', color=GRAY,
               label=tr('Equal estimates', '两法估计相等'))
    pairs.set(xlim=(0, maximum), ylim=(0, maximum),
              xlabel=tr('EFDD damping ratio / %', 'EFDD阻尼比 / %'),
              ylabel=tr('RDT damping ratio / %', '随机减量阻尼比 / %'),
              title=tr(f'(a) Paired estimates, {len(paired)} windows', f'(a) 同窗对照，{len(paired)}窗'))
    pairs.xaxis.set_major_locator(MultipleLocator(1))
    pairs.yaxis.set_major_locator(MultipleLocator(1))
    pairs.legend(frameon=False, loc='lower right')

    for name, values, color in [('EFDD', ev, BLUE), (tr('RDT', '随机减量'), rv, ORANGE)]:
        if not values.size:
            continue
        median = np.median(values)
        pct = np.arange(1, values.size + 1) * 100 / values.size
        cdf.step(np.r_[0, np.sort(values), maximum], np.r_[0, pct, 100], where='post',
                 color=color, label=tr(f'{name} median {median:.3f}%', f'{name}  中位数{median:.3f}%'))
        cdf.vlines(median, 0, 50, colors=color, linestyles=':', linewidth=1)
        cdf.plot(median, 50, 'o', color=color, markersize=4)
    if len(paired):
        cdf.legend(frameon=False, loc='lower right')
    cdf.axhline(50, color=GRAY, linestyle='--', linewidth=.9)
    cdf.set(xlabel=tr('Damping ratio / %', '阻尼比 / %'),
            ylabel=tr('Cumulative window percentage / %', '累计窗口比例 / %'),
            title=tr('(b) Empirical cumulative distributions', '(b) 经验累积分布'),
            ylim=(0, 103), yticks=[0, 25, 50, 75, 100])
    paired.to_csv(out / 'figure23_pairs.csv', index=False)
    return fig


def build_damping_figure(number, out, run, files, language='en'):
    """Render Figures 20–23 after the caller verifies their listed inputs."""
    def tr(en, cn):
        return cn if language == 'cn' else en

    if number == 20:
        fig = _example(out, run, files, tr)
        fig.airmem_data_files = ('figure20_rd_data.csv', 'figure20_efdd_spectrum.csv')
    elif number == 22:
        fig = _wind_bins(pd.read_csv(files['wind_bins.csv']), tr)
    elif number in (21, 23):
        damping = pd.read_csv(files['damping_windows.csv'])
        fig = _distributions(damping, tr) if number == 21 else _paired(out, damping, tr)
        if number == 23:
            fig.airmem_data_files = ('figure23_pairs.csv',)
    else:
        raise ValueError(f'Figure {number} is not a damping figure.')
    for ax in fig.axes:
        if number in (20, 23):
            ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    return fig
