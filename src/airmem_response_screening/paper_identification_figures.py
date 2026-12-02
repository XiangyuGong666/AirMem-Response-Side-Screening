"""Manuscript figures 7–14 from the recurrent-peak identification workflow."""

import json

import h5py
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.signal import get_window

from .analysis import ACC, monitoring_window, peak_csd


BLUE = '#285f90'
ORANGE = '#bd7132'
METHOD_EXAMPLE = (107431, 0.55)
MATCH_EXAMPLES = (METHOD_EXAMPLE, (22369, 32 / 60))
SENSORS = np.arange(1, 13)


def _subplots(size, rows=1, columns=1, **kwargs):
    figure = Figure(figsize=size, layout='constrained')
    axes = figure.subplots(rows, columns, **kwargs)
    for axis in np.atleast_1d(axes).flat:
        axis.spines[['top', 'right']].set_visible(False)
    return figure, axes


def _grid(axis):
    axis.grid(alpha=0.16)
    axis.set_axisbelow(True)


def _example_vector(acceleration, events, window_id, target, config):
    rows = events[events.WindowID == window_id]
    matching = rows[np.isclose(rows.MeasFreq_Hz, target, rtol=0, atol=1e-8)]
    if len(matching) != 1:
        raise ValueError(f'Expected one {target:.4f} Hz event in example window {window_id}.')
    frequency = float(matching.MeasFreq_Hz.iloc[0])
    samples = config['window_samples']
    signal = monitoring_window(acceleration, window_id, samples)
    spectrum = np.fft.rfft(signal * get_window('hann', samples), axis=1)
    frequencies = np.fft.rfftfreq(samples, 1 / config['sampling_hz'])
    matrix, vector = peak_csd(spectrum, frequencies, frequency, config['csd_halfwidth_hz'])
    return frequency, matrix, vector


def build_identification_figure(number, out, run, files, language):
    """Draw a manuscript figure and record the numerical data used in its panels."""
    def label(cn, en):
        return cn if language == 'cn' else en

    def csv(name):
        # Keep the original FFT-bin values where a frequency equals a histogram edge.
        return pd.read_csv(files[name], float_precision='round_trip')

    data_files = []

    def save_data(name, frame, *, index=False):
        frame.to_csv(out / name, index=index)
        data_files.append(name)

    config = run['config']
    windows_per_hour = 3600 * config['sampling_hz'] / config['window_samples']
    if 'groups.csv' in files:
        groups = csv('groups.csv')
        selected = groups[groups.SelectedFundamental].iloc[0]
        fundamental = float(selected.MedianPeakFreq_Hz)
    if 'peak_events.csv' in files:
        events = csv('peak_events.csv')

    frequency_label = label('频率 / Hz', 'Frequency / Hz')
    peak_frequency_label = label('峰频 / Hz', 'Peak frequency / Hz')
    peak_count_label = label('峰事件数', 'Peak-event count')
    group_frequency_label = label('组内频率中位数 / Hz', 'Median group frequency / Hz')
    time_label = label('拼接有效时间 / h', 'Concatenated valid time / h')
    sensor_label = label('测点编号', 'Sensor')

    if number == 7:
        window_id, _ = METHOD_EXAMPLE
        with np.load(files['spectra_vectors.npz'], allow_pickle=False) as spectra:
            frequency = spectra['freq']
            window_index = np.flatnonzero(spectra['WindowID'] == window_id)
            if len(window_index) != 1:
                raise ValueError(f'Expected one spectrum for example window {window_id}.')
            psd = spectra['PSD'][window_index[0]]
        peaks = events.loc[events.WindowID == window_id, ['PeakID', 'MeasFreq_Hz', 'PeakAmplitude']]
        figure, axis = _subplots((8.6, 3.1))
        axis.plot(frequency, psd, color=BLUE, linewidth=1)
        for peak_hz in peaks.MeasFreq_Hz:
            axis.axvline(peak_hz, color=ORANGE, linestyle='--', linewidth=0.9)
        axis.set(
            xlabel=frequency_label,
            ylabel=label('平均 PSD（原记录单位²/Hz）', 'Mean PSD (record-unit²/Hz)'),
            title=label(f'窗口 {window_id} 的平均 PSD 与五个最强局部峰',
                        f'Mean PSD and five strongest local peaks in window {window_id}'),
        )
        _grid(axis)
        save_data('figure07_data.csv', pd.DataFrame({'Frequency_Hz': frequency, 'PSD': psd}))
        save_data('figure07_peaks.csv', peaks)
    elif number == 8:
        window_id, target = METHOD_EXAMPLE
        with h5py.File(files[ACC]) as monitoring:
            frequency, matrix, vector = _example_vector(
                monitoring['analyacc_downsample'], events, window_id, target, config)
        magnitude = abs(matrix) / abs(matrix).max()
        response = abs(vector) / abs(vector).max()
        visible_sensors = int(np.count_nonzero(response >= 0.2))
        figure, (matrix_axis, response_axis) = _subplots((9.7, 4.1), columns=2)
        sensor_edges = np.arange(0.5, 13.5)
        image = matrix_axis.pcolormesh(sensor_edges, sensor_edges, magnitude,
                                      cmap='viridis', vmin=0, vmax=1)
        matrix_axis.set_aspect('equal')
        matrix_axis.set(
            xlabel=sensor_label, ylabel=sensor_label,
            xticks=SENSORS[::2], yticks=SENSORS[::2],
            title=label(f'(a) 窗口 {window_id}，{frequency:.4f} Hz',
                        f'(a) Window {window_id}, {frequency:.4f} Hz'),
        )
        figure.colorbar(image, ax=matrix_axis,
                        label=label('归一化 CSD 幅值', 'Normalized CSD magnitude'))
        response_axis.bar(SENSORS, response, color=BLUE)
        response_axis.set(
            xlabel=sensor_label, ylabel=label('归一化主响应幅值', 'Normalized dominant-vector magnitude'),
            xticks=SENSORS, ylim=(0, 1.05),
            title=label(f'(b) {visible_sensors} 个测点分量达到最大值的 20%',
                        f'(b) {visible_sensors} sensor components ≥20% of the maximum'),
        )
        _grid(response_axis)
        save_data('figure08_csd_data.csv', pd.DataFrame(magnitude))
        save_data('figure08_vector_data.csv', pd.DataFrame({
            'Sensor': SENSORS, 'NormalizedMagnitude': response, 'AtLeast20Percent': response >= 0.2,
        }))
    elif number == 9:
        summary = json.loads(files['summary.json'].read_text(encoding='utf-8'))
        scan_duration = summary['scanned_windows_including_partial'] / windows_per_hour
        counts, time_edges, frequency_edges = np.histogram2d(
            (events.WindowID - 1) / windows_per_hour, events.MeasFreq_Hz,
            bins=(180, 150), range=((0, scan_duration), (0, 5)),
        )
        figure, axis = _subplots((8.6, 3.5))
        image = axis.pcolormesh(time_edges, frequency_edges, np.ma.masked_equal(counts.T, 0),
                                norm=LogNorm(vmin=1, vmax=counts.max()), cmap='viridis')
        figure.colorbar(image, ax=axis, label=peak_count_label)
        axis.set(xlabel=time_label, ylabel=peak_frequency_label,
                 title=label(f'{len(events)} 个峰事件，每峰一条',
                             f'{len(events):,} peak events, one record per peak'))
        save_data('figure09_density.csv', pd.DataFrame(counts.astype(int)))
        for name, edges in [('time', time_edges), ('frequency', frequency_edges)]:
            save_data(f'figure09_{name}_bins.csv',
                      pd.DataFrame({'BinStart': edges[:-1], 'BinEnd': edges[1:]}))
    elif number == 10:
        figure, (all_axis, top_axis) = _subplots((10, 3.7), columns=2)
        score_label = label('三项重复性等权几何平均', 'Equal-weight geometric mean')
        all_axis.scatter(groups.MedianPeakFreq_Hz, groups.ThreeMetricScore, s=18, color=BLUE, alpha=0.8)
        all_axis.scatter(fundamental, selected.ThreeMetricScore, marker='*', s=160,
                         color=ORANGE, edgecolor='black', zorder=4)
        all_axis.set(xlabel=group_frequency_label, ylabel=score_label, xlim=(0, 5),
                     title=label('(a) 全部统一分组', '(a) All uniform groups'))
        top = csv('ranking.csv').head(10).sort_values('ThreeMetricScore')
        positions = np.arange(len(top))
        top_axis.barh(positions, top.ThreeMetricScore,
                      color=[ORANGE if group_id == selected.PeakGroupID else BLUE for group_id in top.PeakGroupID])
        top_axis.set_yticks(positions, [f'{value:.3f}' for value in top.MedianPeakFreq_Hz])
        top_axis.set(xlabel=score_label, ylabel=group_frequency_label,
                     title=label('(b) 有效匹配候选前 10 组', '(b) Ten highest-ranked eligible groups'))
        _grid(all_axis)
        _grid(top_axis)
        columns = ['PeakGroupID', 'MedianPeakFreq_Hz', 'ThreeMetricScore']
        save_data('figure10_all_groups.csv', groups[columns + ['SelectedFundamental']])
        save_data('figure10_top_groups.csv', top[columns + ['OverallRank']])
    elif number == 11:
        valid = groups[groups.ValidMatchedEvents > 0]
        figure, axis = _subplots((8.6, 3.6))
        axis.scatter(valid.MedianPeakFreq_Hz, valid.FE_ModeConsistency, s=23, color=BLUE, alpha=0.85)
        consistency = float(selected.FE_ModeConsistency)
        axis.scatter(fundamental, consistency, marker='*', s=170, color=BLUE,
                     edgecolor='black', linewidth=0.6, zorder=5)
        axis.annotate(f'{fundamental:.3f} Hz\n{consistency:.2%}', (fundamental, consistency),
                      xytext=(28, -3), textcoords='offset points', va='top')
        axis.set(xlabel=group_frequency_label, ylabel=label('有限元匹配一致性', 'FE matching consistency'),
                 xlim=(0, 5), ylim=(0, 1.06), yticks=np.arange(0, 1.01, 0.2))
        _grid(axis)
        save_data('figure11_consistency.csv',
                  valid[['PeakGroupID', 'MedianPeakFreq_Hz', 'FE_ModeConsistency', 'SelectedFundamental']])
    elif number == 12:
        members = events[events.PeakGroupID == selected.PeakGroupID]
        counts = members.MeasFreq_Hz.value_counts().sort_index()
        window_count = members.WindowID.nunique()
        figure, axis = _subplots((8, 3))
        axis.bar(counts.index, counts.values, width=0.84 * config['sampling_hz'] / config['window_samples'],
                 color=BLUE)
        axis.axvline(fundamental, color=ORANGE, linestyle='--',
                     label=label(f'中位数 {fundamental:.3f} Hz', f'Median {fundamental:.3f} Hz'))
        axis.set(xlabel=peak_frequency_label, ylabel=peak_count_label,
                 title=label(f'{len(members)} 个峰事件，{window_count} 个出现窗口',
                             f'{len(members):,} peak events in {window_count:,} windows'))
        axis.legend(frameon=False, loc='upper left')
        _grid(axis)
        save_data('figure12_counts.csv', counts.rename('PeakEventCount').rename_axis('Frequency_Hz').reset_index())
    elif number == 13:
        figure, axes = _subplots((10, 5.8), rows=2, columns=2)
        fe_mode = csv('FE_modal_sensor_z585.csv').uz.to_numpy().reshape(-1, len(SENSORS))[0]
        fe_mode = fe_mode / np.linalg.norm(fe_mode)
        fe_normalized = fe_mode / abs(fe_mode).max()
        row_labels = (label('归一化幅值', 'Normalized magnitude'),
                      label('相位对齐实部', 'Phase-aligned real part'))
        with h5py.File(files[ACC]) as monitoring:
            acceleration = monitoring['analyacc_downsample']
            for col, (window_id, target) in enumerate(MATCH_EXAMPLES):
                frequency, _, vector = _example_vector(acceleration, events, window_id, target, config)
                projection = np.vdot(fe_mode, vector)
                mac = abs(projection) ** 2
                aligned = vector * np.exp(-1j * np.angle(projection)) / abs(vector).max()
                measured_rows = (abs(aligned), aligned.real)
                model_rows = (abs(fe_normalized), fe_normalized)
                for row, axis in enumerate(axes[:, col]):
                    axis.plot(SENSORS, measured_rows[row], 'o-', color=BLUE, linewidth=1.2,
                              label=label('实测单窗', 'Measured window'))
                    axis.plot(SENSORS, model_rows[row], 's--', color=ORANGE, linewidth=1.2,
                              label=label('FE 第 1 阶', 'FE mode 1'))
                    axis.set(xlabel=sensor_label, ylabel=row_labels[row], xticks=SENSORS)
                    _grid(axis)
                axes[0, col].set_title(f'{window_id}, {frequency:.4f} Hz, MAC = {mac:.3f}')
                axes[0, col].legend(frameon=False, fontsize=9)
                save_data(f'figure13_window{window_id}.csv', pd.DataFrame({
                    'WindowID': window_id, 'Frequency_Hz': frequency, 'MAC': mac, 'Sensor': SENSORS,
                    'MeasuredMagnitude': measured_rows[0], 'FEMagnitude': model_rows[0],
                    'MeasuredPhaseAlignedReal': measured_rows[1], 'FEReal': model_rows[1],
                }))
        figure.suptitle(label('采用主分析口径的单窗匹配示例',
                              'Single-window matching examples using the main analysis procedure'))
    elif number == 14:
        comparison = csv('frequency_comparison.csv')
        low_groups = groups[groups.PeakGroupID.isin(comparison.PeakGroupID)].sort_values('MedianPeakFreq_Hz')
        time_edges = np.arange(0, 1921, 60)
        counts = [
            np.histogram((events.loc[events.PeakGroupID == group_id, 'WindowID'].unique() - 1)
                         / windows_per_hour, time_edges)[0]
            for group_id in low_groups.PeakGroupID
        ]
        time_bins = [f'{start}..{end}h' for start, end in zip(time_edges[:-1], time_edges[1:])]
        save_data('figure14_time_counts.csv',
                  pd.DataFrame(counts, index=pd.Index(low_groups.PeakGroupID, name='PeakGroupID'),
                               columns=time_bins), index=True)
        save_data('figure14_occurrences.csv',
                  low_groups[['PeakGroupID', 'MedianPeakFreq_Hz', 'OccurrenceCount', 'SelectedFundamental']])
        figure, (count_axis, time_axis) = _subplots((10, 6.8), columns=2,
                                                 gridspec_kw={'width_ratios': (1.05, 1.35)})
        positions = np.arange(len(low_groups))
        tick_labels = [f'{value:.3f}' for value in low_groups.MedianPeakFreq_Hz]
        bars = count_axis.barh(positions, low_groups.OccurrenceCount,
                               color=[ORANGE if is_selected else BLUE for is_selected in low_groups.SelectedFundamental])
        count_axis.bar_label(bars, padding=2, fontsize=10)
        count_axis.set(xlabel=label('不同出现窗口数', 'Distinct occurrence windows'), ylabel=group_frequency_label,
                       xlim=(0, low_groups.OccurrenceCount.max() * 1.2),
                       title=label(f'(a) 全部 {len(low_groups)} 个低频组',
                                   f'(a) All {len(low_groups)} low-frequency groups'))
        count_axis.set_yticks(positions, tick_labels)
        count_axis.invert_yaxis()
        _grid(count_axis)
        image = time_axis.pcolormesh(time_edges, np.arange(len(low_groups) + 1) - 0.5,
                                     counts, cmap='Blues', shading='flat')
        time_axis.set(xlabel=time_label, title=label('(b) 每 60 h 的检出窗口数',
                                                    '(b) Occurrences per 60-h block'))
        time_axis.set_yticks(positions, tick_labels)
        time_axis.invert_yaxis()
        figure.colorbar(image, ax=time_axis, label=label('窗口数', 'Window count'))
    else:
        raise ValueError(f'Figure {number} is outside the identification figures (7–14).')

    figure.airmem_data_files = tuple(data_files)
    return figure
