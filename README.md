# AirMem Response-Side Screening

This desktop application and Python package reproduce Figures 3–23 of the V19.2 response-side screening manuscript. The workflow recomputes recurrent-peak identification, CSD–MAC matching, equivalent added mass, and EFDD/RDT damping from 10 Hz monitoring records. V19.2 and V19.0 contain the same figure panels and use the same numerical baseline for these figures. The excitation-side package is a separate project.

## Inputs

Extract `AirMem_monitoring_10Hz_2022Q4.zip` from the [open monitoring dataset](https://doi.org/10.5281/zenodo.23994733). Select the extracted `2022Q4` directory or its parent. The response-side workflow reads the 12-channel vertical acceleration MAT file, the synchronized wind speed MAT file, and the public calendar CSV.

For Figure 3, the manuscript uses the acquisition times in 1,875 original files. If you have these records, select the optional ZIP of timestamp-named NPZ files with the `time` vectors, or give the original timestamped MAT directory to `--original-time`. With the public calendar CSV alone, 91 days agree with the manuscript-basis calculation. On 31 December the public result is 23.891333 h and the original-time result is 23.997778 h, a difference of 6.4 min. The source is labeled in the figure and its manifest. It affects Figure 3 only.

The package includes the [bare FE model exports](src/airmem_response_screening/model_inputs/README.md) for sensor locations, frequencies, and mass-normalized mode shapes. The software calculates the modal mass and corrected frequencies from them. These exports are sufficient to reproduce the FE drawings and do not require an ANSYS run.

## Windows desktop

Download and run [AirMem-Response-Side-Screening.exe](https://github.com/XiangyuGong666/AirMem-Response-Side-Screening/releases/download/v0.1.3/AirMem-Response-Side-Screening.exe) from [Release v0.1.3](https://github.com/XiangyuGong666/AirMem-Response-Side-Screening/releases/tag/v0.1.3). It includes the Python runtime, the Tk interface and the bare FE inputs. The monitoring dataset is a separate download.

1. Click **Select monitoring data** and choose the local data directory. Use **Optional time-vector ZIP** for the manuscript time basis in Figure 3.
2. Click **Run monitoring calculation** and select a destination. For a previous complete calculation, use **Open completed run**. Keep the matching monitoring files accessible for Figures 8, 13 and 20.
3. Choose **English** or **简体中文** to preview and export a selected figure, or click **Export all figures in both languages**. **Open this run’s output** opens the run folder.

The [v0.1.2 public release](https://github.com/XiangyuGong666/AirMem-Response-Side-Screening/releases/tag/v0.1.2) provides the earlier V19.0 English-only interface.

## Command line

Install with Python 3.11 or 3.12.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install .
.venv/Scripts/airmem-response reproduce --data-root D:/monitoring --output D:/response-run
```

`reproduce` computes the results in a new or empty directory, then exports all 21 figures in Chinese and English. Append `--original-time D:/time_vectors_V181.zip` for the manuscript time basis. Use `--language en` or `--language cn` to export just one language. The Windows executable also accepts `--batch reproduce` followed by these options.

`calculate` runs the numerical stage. `plot` accepts explicit figure numbers or `all` and defaults to English. It accepts v0.1.2 or newer completed runs with verified inputs and intermediates.

```powershell
.venv/Scripts/airmem-response calculate D:/monitoring D:/response-calculation
.venv/Scripts/airmem-response plot D:/response-calculation 7 12 20 --language both
.venv/Scripts/python -m airmem_response_screening
```

Results go to `figures/`. Figure 7, for example, yields `fig07.png`, `fig07.pdf`, `fig07_cn.png` and `fig07_cn.pdf`. Chinese export requires SimSun or an equivalent installed CJK font. The PDF preserves vector elements and text for publication output. Heatmaps and fine FE meshes may use raster layers.

## Manuscript figure map

| Figure | Calculation or model input |
| --- | --- |
| 3 | Daily calendar coverage from original time vectors or the public index |
| 4 | Membrane and cable mesh, plus the 12 accelerometer locations |
| 5 | Bare FE frequencies through 5 Hz and adjacent spacings |
| 6 | Signed normal displacement of the first six bare model modes |
| 7 | Mean PSD and five local peaks in window 107431 |
| 8 | Normalized CSD magnitude matrix and dominant vector amplitudes at 0.550 Hz in window 107431 |
| 9 | All peak events across the concatenated valid-time record |
| 10 | Full group scores and top ten groups |
| 11 | FE modal matching consistency across eligible groups |
| 12 | Frequency distribution of the selected group |
| 13 | Two measured and FE vector examples with amplitudes and phase-aligned real parts |
| 14 | Distinct-window counts and 60-hour occurrence blocks for low-frequency groups |
| 15 | Added surface mass versus predicted fundamental frequency, with detail inset |
| 16 | First-mode signed displacement in mass-normalized units and FE mesh geometry |
| 17 | Bare, corrected and measured frequencies, and nearest-frequency deviations |
| 18 | Median PSD by wind band, with a low-frequency inset |
| 19 | Median in-band variance shares in fixed frequency neighborhoods |
| 20 | Window 30087 RD signature, envelope fit and local EFDD singular-value spectrum |
| 21 | EFDD and RDT passing-window damping distributions |
| 22 | Damping medians, interquartile ranges and counts by wind band |
| 23 | Paired damping estimates and empirical cumulative distributions |

Figure 1 is a methods flowchart. Figure 2 is a site photograph. The software draws the computational figures from numerical inputs and run results.

## Verify a full run

```powershell
.venv/Scripts/python scripts/check-v19.py D:/response-run --require-bilingual
```

`run.json` records the input and analysis fingerprints, method settings and status. `figure_manifest.json` records source and renderer hashes, the Figure 3 time basis, and the PNG, PDF and applicable plotting CSV hashes. The checker is independent of calculation and plotting.

The manuscript comparison values include 26,399 screened windows, 131,995 peaks and 118 groups. The selected group is first at 0.550 Hz, with 1,261 events in 1,245 distinct windows. The calibrated added mass is 1.33334 kg/m². EFDD and RDT pass 1,233 and 653 windows and have medians of 0.550% and 0.752%. Both pass in 648 windows.

## Build the Windows executable

```powershell
.venv/Scripts/python -m pip install . pyinstaller==6.20.0
powershell -ExecutionPolicy Bypass -File scripts/build-windows.ps1 -Python .venv/Scripts/python.exe -OutputRoot D:/AirMemBuild
```

The executable is written to `D:/AirMemBuild/dist/AirMem-Response-Side-Screening.exe`. The code uses the MIT license. The [FE input attribution](src/airmem_response_screening/model_inputs/README.md) and [monitoring data record](https://doi.org/10.5281/zenodo.23994733) describe the terms for those inputs.
