"""Render and export Figures 3–23 from a verified monitoring run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

from . import ANALYSIS_BASELINE, MANUSCRIPT, __version__
from .analysis import ACC, ASSETS, digest, resolve_monitoring, write_json
from .figure_style import figure_style, require_figure_fonts


TITLES = {
    3: 'Daily monitoring coverage',
    4: 'FE geometry and accelerometers',
    5: 'FE frequencies and spacing',
    6: 'First six signed normal mode shapes',
    7: 'Single-window PSD and five strongest peaks',
    8: 'CSD matrix and dominant response vector',
    9: 'All peak-event time-frequency density',
    10: 'Uniform grouping and repeatability ranking',
    11: 'FE matching consistency',
    12: 'Selected-group frequency distribution',
    13: 'Two single-window matching examples',
    14: 'Low-frequency groups and occurrences',
    15: 'Added mass and fundamental frequency',
    16: 'Signed normal displacement of mode 1',
    17: 'Frequency comparison with one added-mass parameter',
    18: 'Median spectra by wind conditions',
    19: 'Variance fractions in fixed neighborhoods',
    20: 'Single-window damping estimation',
    21: 'Passing damping distributions',
    22: 'Damping estimates across wind bins',
    23: 'Paired damping estimates and empirical CDF',
}
TITLES_CN = dict(zip(TITLES, (
    '每日监测数据覆盖时长', '有限元模型与加速度测点', '有限元频率和相邻频差',
    '前六阶有符号法向振型', '单窗功率谱和五个最强谱峰', '互谱矩阵与主响应向量',
    '全部峰事件时频密度', '统一频率分组与重复性排序', '有限元匹配一致性',
    '入选基频组频率分布', '两个单窗复振型匹配示例', '低频组出现次数和时序',
    '附加面质量与基频', '一阶有符号法向位移', '统一附加质量修正前后频率比较',
    '不同风速条件的中位功率谱', '固定频率邻域的方差占比', '单窗阻尼识别示例',
    '质量门通过样本的阻尼分布', '分风速档阻尼统计', '成对阻尼估计和经验分布',
), strict=True))
EXCLUDED = {'1': 'Methods flowchart', '2': 'Site photograph'}
MODEL_FILES = {'full_model_pure.mac', 'modes600.npz', 'FE_modal_sensor_z585.csv'}

# Input files actually read during rendering. Their hashes are checked against the run.
PLOT_INPUTS = {
    3: ('summary.json', 'coverage_daily.csv'),
    4: ('full_model_pure.mac',),
    5: ('model_mass.csv',),
    6: ('full_model_pure.mac', 'modes600.npz', 'model_mass.csv'),
    7: ('spectra_vectors.npz', 'peak_events.csv'),
    8: (ACC, 'peak_events.csv'),
    9: ('summary.json', 'peak_events.csv'),
    10: ('groups.csv', 'ranking.csv'),
    11: ('groups.csv',),
    12: ('groups.csv', 'peak_events.csv'),
    13: (ACC, 'peak_events.csv', 'FE_modal_sensor_z585.csv'),
    14: ('groups.csv', 'peak_events.csv', 'frequency_comparison.csv'),
    15: ('summary.json', 'model_mass.csv'),
    16: ('full_model_pure.mac', 'modes600.npz', 'model_mass.csv'),
    17: ('frequency_comparison.csv', 'model_mass.csv'),
    18: ('spectra_vectors.npz',),
    19: ('energy.npz', 'spectra_vectors.npz'),
    20: (ACC, 'groups.csv', 'peak_events.csv', 'damping_windows.csv'),
    21: ('damping_windows.csv',),
    22: ('wind_bins.csv',),
    23: ('damping_windows.csv',),
}


def read_run(out):
    run = json.loads((Path(out) / 'run.json').read_text(encoding='utf-8'))
    if (run.get('status') != 'complete' or run.get('run_schema') != 2
            or run.get('manuscript') not in (ANALYSIS_BASELINE, MANUSCRIPT)):
        raise ValueError('Run the monitoring calculation with v0.1.2 or later.')
    return run


def available_figures(out):
    run = read_run(out)
    return [number for number in TITLES if number != 3 or 'coverage_daily.csv' in run['outputs']]


def build(number, out, data_root=None, *, language='en'):
    """Build one Matplotlib figure and record the inputs used by that rendering."""
    out = Path(out).resolve()
    if number not in TITLES:
        raise ValueError(f'Figure {number} is outside the supported range (3–23).')
    if language not in ('en', 'cn'):
        raise ValueError(f'Unsupported figure language: {language}')
    run = read_run(out)
    if number == 3 and 'coverage_daily.csv' not in run['outputs']:
        raise FileNotFoundError('Figure 3 requires the public calendar CSV or original time vectors.')
    sources = {}
    files = {}
    for name in PLOT_INPUTS[number]:
        unchanged = False
        if name == ACC:
            record = run['inputs'][name]
            expected = record['sha256']
            path = resolve_monitoring(data_root or Path(record['path']).parent) / ACC
            stat = path.stat()
            unchanged = (path == Path(record['path']) and stat.st_mtime_ns == record.get('mtime_ns')
                         and stat.st_size == record['bytes'])
            origin = 'monitoring acceleration'
        elif name in MODEL_FILES:
            path = ASSETS / name
            expected = run['inputs'][name]['sha256']
            origin = 'bare FE input'
        else:
            path = out / name
            expected = run['outputs'].get(name)
            origin = 'current calculation'
        if not path.is_file() or expected is None:
            raise ValueError(f'Figure {number}: required input {name} is missing from this calculation.')
        if not unchanged and digest(path) != expected:
            raise ValueError(f'Figure {number}: {name} differs from the completed calculation. Recalculate from monitoring data.')
        files[name] = path
        sources[name] = {'origin': origin, 'sha256': expected}

    if 7 <= number <= 14:
        from .paper_identification_figures import build_identification_figure as render
    elif number >= 20:
        from .paper_damping_figures import build_damping_figure as render
    else:
        from .paper_model_figures import build_model_figure as render
    with matplotlib.rc_context(figure_style(language)):
        fig = render(number, out, run, files, language)
    fig.airmem_language = language
    fig.airmem_sources = sources
    fig.airmem_renderer = render.__module__.rsplit('.', 1)[-1] + '.py'
    fig.airmem_run_sha256 = digest(out / 'run.json')
    return fig


def export(fig, number, out):
    out = Path(out).resolve()
    language = fig.airmem_language
    title = (TITLES if language == 'en' else TITLES_CN)[number]
    # Preserve the historical English filenames used by existing callers.
    stem = f'fig{number:02d}' + ('_cn' if language == 'cn' else '')
    target = out / 'figures'
    target.mkdir(exist_ok=True)
    png, pdf = target / f'{stem}.png', target / f'{stem}.pdf'
    manifest = out / 'figure_manifest.json'
    run_hash = digest(out / 'run.json')
    if fig.airmem_run_sha256 != run_hash:
        raise ValueError('The completed run changed while the figure was being generated.')
    data = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
    if data.get('manuscript') != MANUSCRIPT or data.get('figure_schema') != 2:
        data = {'manuscript': MANUSCRIPT, 'figure_schema': 2, 'software_version': __version__,
                'language': 'en', 'figures': {}, 'excluded': EXCLUDED}
    sidecars = {name: digest(out / name) for name in getattr(fig, 'airmem_data_files', ())}
    with TemporaryDirectory(prefix='.export-', dir=out) as staging:
        stage = Path(staging)
        with matplotlib.rc_context(figure_style(language)):
            fig.savefig(stage / png.name, dpi=220, facecolor='white')
            fig.savefig(stage / pdf.name, facecolor='white')
        item = {
            'title': title, 'language': language,
            'png': png.relative_to(out).as_posix(), 'pdf': pdf.relative_to(out).as_posix(),
            'plot_sha256': digest(Path(__file__)),
            'renderer': fig.airmem_renderer, 'renderer_sha256': digest(Path(__file__).with_name(fig.airmem_renderer)),
            'style_sha256': digest(Path(__file__).with_name('figure_style.py')),
            'run_sha256': run_hash, 'sources': fig.airmem_sources, 'plot_data_sha256': sidecars,
            'output_sha256': {'png': digest(stage / png.name), 'pdf': digest(stage / pdf.name)},
        }
        if number == 3:
            summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
            item['coverage_source'] = summary['coverage_source']
            item['same_time_input_type_as_manuscript'] = item['coverage_source'] == 'original time vectors'
        key = 'figures' if language == 'en' else 'figures_cn'
        data.setdefault(key, {})[str(number)] = item
        write_json(stage / manifest.name, data)
        (stage / png.name).replace(png)
        (stage / pdf.name).replace(pdf)
        (stage / manifest.name).replace(manifest)
    return png, pdf


def export_figures(numbers, out, data_root=None, languages=('en',), progress=None):
    """Yield each figure number, language and pair of exported paths."""
    require_figure_fonts(languages)
    total = len(numbers) * len(languages)
    for index, number in enumerate(numbers):
        for offset, language in enumerate(languages):
            if progress:
                done = index * len(languages) + offset
                progress(100 * done / total, f'Exporting Figure {number:02d} ({language}) · {done + 1}/{total}')
            fig = build(number, out, data_root, language=language)
            png, pdf = export(fig, number, out)
            fig.clear()
            yield number, language, png, pdf
