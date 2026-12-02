"""Compare a completed monitoring run and figure exports with the V19 manuscript.

This independent checker is never imported by the analysis or figures.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def validate_figure_exports(root, manifest, run, coverage_source, check, require_figures, require_bilingual):
    schema = manifest.get('figure_schema', 1)
    if schema not in (1, 2):
        raise ValueError(f'Unknown figure manifest schema: {schema}')
    if require_bilingual and schema != 2:
        raise ValueError('Bilingual verification requires the current figure manifest. Export both languages again.')
    numbers = set(range(3 if coverage_source else 4, 24))
    check('Flowchart and site photograph excluded', sorted(manifest['excluded']), ['1', '2'])
    editions = [('en', manifest['figures'], require_figures or require_bilingual),
                ('cn', manifest.get('figures_cn', {}), require_bilingual)]
    run_hash = sha256(root / 'run.json')
    available = set()
    for language, items, required in editions:
        actual = set(map(int, items))
        if required:
            label = 'English' if language == 'en' else 'Chinese'
            check(f'Complete {label} figure set (excluding 1 and 2)', sorted(actual), sorted(numbers))
        elif not actual.issubset(numbers):
            raise AssertionError(f'Unexpected {language} figure numbers: {sorted(actual - numbers)}')
        available.update(actual)
        for number, item in items.items():
            label = f'Figure {number} ({language})'
            np.testing.assert_equal(item['run_sha256'], run_hash, err_msg=f'{label}: run fingerprint')
            if not item['sources']:
                raise AssertionError(f'{label}: no sources recorded')
            for name, source in item['sources'].items():
                origin = source['origin']
                if origin == 'current calculation':
                    expected = run['outputs'][name]
                elif origin in ('monitoring acceleration', 'bare FE input'):
                    expected = run['inputs'][name]['sha256']
                else:
                    raise AssertionError(f'{label}: unknown input origin {origin!r}')
                np.testing.assert_equal(source['sha256'], expected, err_msg=f'{label}: {name} fingerprint')
            for suffix in ('pdf', 'png'):
                relative = Path(item[suffix].replace('\\', '/'))
                if schema == 2:
                    stem = f'fig{int(number):02d}' + ('_cn' if language == 'cn' else '')
                    np.testing.assert_equal(relative.as_posix(), f'figures/{stem}.{suffix}', err_msg=label)
                path = root / relative
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(f'{label}: missing or empty export {path}')
                np.testing.assert_equal(sha256(path), item['output_sha256'][suffix], err_msg=str(path))
            if schema == 2:
                np.testing.assert_equal(item['language'], language, err_msg=label)
                for key in ('plot_sha256', 'renderer_sha256', 'style_sha256'):
                    if not re.fullmatch(r'[0-9a-f]{64}', item[key]):
                        raise AssertionError(f'{label}: invalid {key}')
                for name, digest in item['plot_data_sha256'].items():
                    np.testing.assert_equal(sha256(root / name), digest, err_msg=f'{label}: {name} fingerprint')
            if number == '3':
                check(f'{label} coverage basis and manuscript time-input flag',
                      [item['coverage_source'], item['same_time_input_type_as_manuscript']],
                      [coverage_source, coverage_source == 'original time vectors'])
    if require_bilingual:
        for number in sorted(numbers):
            en = manifest['figures'][str(number)]
            cn = manifest['figures_cn'][str(number)]
            references = ('sources', 'renderer', 'renderer_sha256', 'style_sha256', 'plot_data_sha256')
            for field in references:
                np.testing.assert_equal(en[field], cn[field], err_msg=f'Figure {number}: bilingual {field}')
    return available


def validate(root, require_figures=False, require_bilingual=False):
    run=json.loads((root/'run.json').read_text(encoding='utf-8'))
    s=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    checks=[]
    def check(label, actual, expected, atol=0):
        if atol:
            np.testing.assert_allclose(actual,expected,rtol=0,atol=atol,err_msg=label)
        else:
            np.testing.assert_equal(actual,expected,err_msg=label)
        checks.append(label)
    for name,expected_hash in run['outputs'].items():
        check(f'Analysis output digest: {name}',sha256(root/name),expected_hash)
    check('Samples, total scan, selected windows, peak events, matched events, groups, ranked groups',
          [s[k] for k in ['sample_count','scanned_windows_including_partial','window_count','events','matched','groups','eligible']],
          [67285219,112143,26399,131995,117006,118,106])
    sc=pd.read_csv(root/'window_screening.csv')
    check('Every scanned window appears in the screening ledger',len(sc),112143)
    check('Last end-aligned window: start, flag and high-wind decision',
          [int(sc.StartSample.iloc[-1]),bool(sc.EndAligned.iloc[-1]),bool(sc.Selected.iloc[-1])],
          [67284619,True,False])
    check('End-aligned window mean wind',sc.WindMean_mps.iloc[-1],1.1395,1.e-6)
    check('Full-record wind-speed mean and duration',[s['mean_monitoring_wind_mps'],s['monitoring_hours']],
          [2.2094401553520284,1869.0338611111111],5.e-7)
    # Frequencies on a bin boundary must keep their serialized binary value.
    e=pd.read_csv(root/'peak_events.csv', float_precision='round_trip')
    check('All screened windows contribute exactly five local peaks',e.groupby('WindowID').size().to_numpy(),np.full(26399,5))
    check('Peak ledger window IDs are those screened from wind',e.WindowID.unique(),sc.loc[sc.Selected,'WindowID'].to_numpy())
    g=s['selected']
    check('Group rank, occurrences, events, matched-mode vote counts and pair count',
          [g['OverallRank'],g['OccurrenceCount'],g['PeakEventCount'],*json.loads(g['Votes']).values(),g['ShapePairCount']],
          [1,1245,1261,1241,20,794430])
    check('Fundamental frequency and frequency spread', [g['MedianPeakFreq_Hz'],g['StdPeakFreq_Hz']],[.550,.015331],.0000005)
    check('Equal-peak representative vs FE mode 1 MAC',g['RepresentativeMode1MAC'],.25684,.000005)
    check('Equivalent areal added mass',s['mass']['ma'],1.33334,.000005)
    f=pd.read_csv(root/'frequency_comparison.csv');f=f[~f.Calibration]
    check('17 comparison groups outside calibration',len(f),17)
    check('Median nearest-frequency deviations before and after correction',
          f[['BeforeError','AfterError']].abs().median().tolist(),[3.99,2.01],.005)
    ef,rd=[s['damping'][k] for k in ('EFDD','RDT')]
    check('Damping windows, passes and paired fraction <=1%',
          [s['damping_windows'],ef['passing'],rd['passing'],s['paired'],ef['paired_at_most_one_percent'],rd['paired_at_most_one_percent']],
          [1245,1233,653,648,578,455])
    check('All-pass and paired medians (%)',
          [ef['median'],rd['median'],ef['paired_median'],rd['paired_median']],[.550,.752,.545,.749],.0005)
    w=pd.read_csv(root/'wind_bins.csv')
    check('Wind-bin counts',w[['all_windows','fundamental_windows','EFDD_n','RDT_n']].to_numpy(),
          [[17620,582,574,321],[6449,391,388,195],[1786,181,180,90],[442,73,73,41],[84,16,16,5],[18,2,2,1]])
    check('Wind-bin medians (%)',w[['EFDD_median','RDT_median']].to_numpy(),
          [[.568,.810],[.553,.695],[.490,.687],[.474,.623],[.550,.983],[.288,.592]],.0005)
    d=pd.read_csv(root/'damping_windows.csv').set_index('WindowID')
    base=pd.read_csv(root/'selected_members.csv')
    check('Damping covers every distinct selected-group window exactly once',d.index.to_numpy(),np.sort(base.WindowID.unique()))
    check('Example 30087 RDT (%)',100*d.loc[30087,'RDT'],.84,.005)
    coverage_source = s['coverage_source']
    if coverage_source == 'original time vectors':
        check('Original time-vector file count',len(pd.read_csv(root/'coverage_files.csv')),1875)
    if coverage_source is not None:
        expected_last_day = {'public Zenodo calendar index': 23.891333333333336,
                             'original time vectors': 23.997777777777777}[coverage_source]
        if coverage_source == 'public Zenodo calendar index':
            check('Public calendar input fingerprint recorded', 'paper1_calendar_2022Q4.csv' in run['inputs'], True)
        daily = pd.read_csv(root / 'coverage_daily.csv')
        check('Daily coverage spans all 92 calendar dates', daily.date.to_numpy(),
              pd.date_range('2022-10-01', '2022-12-31').strftime('%Y-%m-%d').to_numpy())
        check('December 31 coverage uses the declared time basis (hours)', daily.coverage_h.iloc[-1], expected_last_day, 1.e-8)
    manifest_path = root / 'figure_manifest.json'
    if (require_figures or require_bilingual) and not manifest_path.is_file():
        raise FileNotFoundError('No figure manifest. Run the figure export before verification.')
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        available = validate_figure_exports(root, manifest, run, coverage_source, check, require_figures, require_bilingual)
        if available:
            checks.append('Every listed figure, plot-data file and source fingerprint agrees with its completed run')
        if require_bilingual:
            checks.append('Both languages use the same source data and renderers')
        schema2 = manifest.get('figure_schema') == 2

        def plot_csv(number, filename, **options):
            if schema2:
                for entries in (manifest['figures'], manifest.get('figures_cn', {})):
                    item = entries.get(str(number))
                    if item is not None and filename not in item['plot_data_sha256']:
                        raise AssertionError(f'Figure {number}: missing recorded fingerprint for {filename}')
            return pd.read_csv(root / filename, **options)

        if schema2 and 5 in available:
            modes = plot_csv(5, 'figure05_mode_spacing.csv')
            gaps = modes.SpacingToNextMode_Hz.dropna().to_numpy()
            check('Figure 5 has 580 modes and 579 adjacent spacings', [len(modes), len(gaps)], [580, 579])
            check('Figure 5 adjacent spacings agree with the modal library', gaps, np.diff(modes.Bare_Hz), 1.e-12)
            check('Figure 5 minimum, median, mean and largest spacing (Hz)',
                  [gaps.min(), np.median(gaps), gaps.mean(), gaps.max()],
                  [.000156, .0040964, .00752593086355786, .26715925], 1.e-10)
        if schema2 and 8 in available:
            csd = plot_csv(8, 'figure08_csd_data.csv').to_numpy()
            vector = plot_csv(8, 'figure08_vector_data.csv')
            check('Figure 8 has a normalized symmetric 12-by-12 CSD magnitude', [*csd.shape, csd.max()], [12, 12, 1])
            check('Figure 8 CSD magnitude is symmetric', csd, csd.T, 1.e-12)
            check('Figure 8 marks five of twelve sensors at or above 20% of the maximum',
                  [len(vector), vector.AtLeast20Percent.sum(), vector.NormalizedMagnitude.max()], [12, 5, 1])
            check('Figure 8 sensor flags apply the 20% criterion',
                  vector.AtLeast20Percent.to_numpy(), vector.NormalizedMagnitude.to_numpy() >= .2)
        if 9 in available:
            density = plot_csv(9, 'figure09_density.csv').to_numpy()
            check('Figure 9 histogram includes every recorded peak event', density.sum(), len(e))
            if schema2:
                windows_per_hour = 3600 * run['config']['sampling_hz'] / run['config']['window_samples']
                time = (e.WindowID - 1) / windows_per_hour
                check('Figure 9 time-frequency bounds include the end-aligned window',
                      s['scanned_windows_including_partial'] / windows_per_hour, 1869.05, 1.e-10)
                expected, time_edges, frequency_edges = np.histogram2d(
                    time, e.MeasFreq_Hz, bins=(180, 150), range=((0, 1869.05), (0, 5)))
                for dimension, edges in [('time', time_edges), ('frequency', frequency_edges)]:
                    bins = plot_csv(9, f'figure09_{dimension}_bins.csv')
                    check(f'Figure 9 {dimension} bin edges', bins[['BinStart', 'BinEnd']].to_numpy(),
                          np.column_stack((edges[:-1], edges[1:])), 1.e-10)
                check('Figure 9 counts in every time-frequency bin', density, expected)
        if schema2 and 13 in available:
            for window, frequency, mac in [(107431, .55, .4302120484918902),
                                           (22369, 32 / 60, .3920921367501138)]:
                match = plot_csv(13, f'figure13_window{window}.csv')
                check(f'Figure 13 window {window}: sample, frequency and matched MAC',
                      match[['WindowID', 'Frequency_Hz', 'MAC']].to_numpy(),
                      np.tile([window, frequency, mac], (12, 1)), 1.e-10)
                check(f'Figure 13 window {window}: twelve normalized sensor components',
                      [len(match.Sensor.unique()), match.MeasuredMagnitude.max(), match.FEMagnitude.max()], [12, 1, 1])
        if 14 in available:
            heat = plot_csv(14, 'figure14_time_counts.csv', index_col=0)
            counts = e[e.PeakGroupID.isin(heat.index)].groupby('PeakGroupID').WindowID.nunique()
            check('Figure 14 time counts sum to distinct occurrences per group',
                  heat.sum(axis=1).to_numpy(), counts.loc[heat.index].to_numpy())
            if schema2:
                occurrences = plot_csv(14, 'figure14_occurrences.csv')
                check('Figure 14 has all 18 low-frequency groups in 32 time blocks', list(heat.shape), [18, 32])
                check('Figure 14 bar counts and heatmap rows use the same group order',
                      occurrences.PeakGroupID.to_numpy(), heat.index.to_numpy())
                check('Figure 14 bar counts match the heatmap totals',
                      occurrences.OccurrenceCount.to_numpy(), heat.sum(axis=1).to_numpy())
        if schema2 and 16 in available:
            shape = plot_csv(16, 'figure16_mode1_data.csv')
            signed = shape.NetAlignedSignedDisplacement.to_numpy()
            area = shape.ElementArea_m2.to_numpy()
            beta = np.dot(area, signed) / np.dot(area, np.abs(signed))
            check('Figure 16 mode shape covers 21,662 membrane elements', len(shape), 21662)
            check('Figure 16 area-weighted signed normal displacement reproduces beta1', beta, s['mass']['beta1'], 1.e-8)
            check('Figure 16 mode 1 net and opposite-direction area shares',
                  [area[signed > 0].sum() / area.sum(), area[signed < 0].sum() / area.sum()],
                  [.4438583933140, .5558859585256], 1.e-8)
        if schema2 and 19 in available:
            energy = plot_csv(19, 'figure19_variance_ranking.csv')
            with np.load(root / 'energy.npz', allow_pickle=False) as data, np.load(root / 'spectra_vectors.npz', allow_pickle=False) as spectra:
                centers, shares = data['centers'], data['shares']
                high_wind = spectra['WindMean_mps'] >= 7
            for label, samples, window_count in [('all', shares, 26399), ('ge7', shares[high_wind], 102)]:
                block = energy[energy.WindSet == label]
                medians = np.median(samples, axis=0)
                order = np.argsort(-medians, kind='stable')
                check(f'Figure 19 {label}: nineteen ranked neighborhoods and window counts',
                      block[['Rank', 'WindowCount']].to_numpy(),
                      np.column_stack((np.arange(1, 20), np.full(19, window_count))))
                check(f'Figure 19 {label}: ranking and plotted percentages from the run',
                      block[['Center_Hz', 'MedianVarianceFraction_percent']].to_numpy(),
                      np.column_stack((centers[order], medians[order])), 1.e-10)
            fundamental = energy[np.isclose(energy.Center_Hz, .55)].set_index('WindSet').loc[['all', 'ge7']]
            check('Figure 19 fixed 0.55 Hz neighborhood ranks 17th overall and fifth at 7 m/s and above',
                  fundamental.Rank.to_numpy(), [17, 5])
        if 20 in available:
            decay = plot_csv(20, 'figure20_rd_data.csv')
            spectrum = plot_csv(20, 'figure20_efdd_spectrum.csv')
            check('Figure 20 normalized RDT trace spans 146 samples at 10 Hz',
                  decay.Time_s.to_numpy(), np.arange(146) / 10, 1.e-12)
            check('Figure 20 normalized trace and fitted envelope',
                  [decay.RD.iloc[0], decay.EnvelopeFit.iloc[0], decay.EnvelopeFit.iloc[-1]],
                  [1, 1.5261605447612463, 1.014089553107191], 1.e-8)
            check('Figure 20 local EFDD spectrum has 159 lines and the expected leading peak',
                  [len(spectrum), spectrum.Frequency_Hz.loc[spectrum.FirstSingularValue.idxmax()]],
                  [159, .5395833333333333], 1.e-12)
        if 23 in available:
            methods = ['EFDD', 'RDT']
            paired = plot_csv(23, 'figure23_pairs.csv', usecols=['WindowID', *methods]).set_index('WindowID')
            pd.testing.assert_frame_equal(paired[methods], d.loc[d.EFDD_gate & d.RDT_gate, methods])
            checks.append('Figure 23 contains all 648 same-window pairs used by both panels')
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--require-figures',action='store_true',help='Require every available English manuscript figure.')
    parser.add_argument('--require-bilingual',action='store_true',help='Require every available manuscript figure in English and Chinese.')
    args=parser.parse_args()
    for label in validate(args.run,args.require_figures,args.require_bilingual):print(f'PASS: {label}')
