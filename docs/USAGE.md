# Usage

Run commands from the repository root. Dependencies are pinned in `uv.lock`; Python 3.13 is the tested interpreter.

## Validation

```bash
uv sync --frozen --extra plot
uv run --no-sync python validation/recompute_metrics.py validation/matchups_2020.csv.gz --output runs/validation --plot
uv run --no-sync python validation/verify_full_metrics.py validation/matchups_2020.csv.gz --output runs/validation/check.json
```

The supplied UTF-8 CSV is losslessly compressed with gzip and contains 97,062 events at 479 AERONET sites in 2020, including events with no valid satellite retrieval. It retains all 27 source columns; the fields below are used for metric calculation. The `.sha256` file gives the compressed-file checksum. No manual decompression is required.

Each CSV row represents one independent site–overpass event. Required columns are `pass_id`, `site`, `aeronet_aod550`, `sedla_aod`, `maiac_aod`, and `db_aod`. `pass_id` must be unique and ground-reference values must be finite. Leave missing satellite values blank. Optional `validity_code` must equal `4 × SEDLA_valid + 2 × MAIAC_valid + DB_valid`; optional `aeronet_n_obs` must be at least 2.

Outputs contain overall and common-sample metrics, eight product-availability combinations, AERONET AOD strata, and high-AOD statistics. Metrics include N, station count, RMSE, MAE, mean bias, Pearson R, and the fraction within `±(0.05 + 0.15 × AERONET AOD)`. Empty-group metrics are null. No IMS screening is applied.

`verify_full_metrics.py` checks the complete table against the statistics in `validation/reference/`. The optional `--plot` flag adds a validation overview as `overview.png`.

## ONNX inference

```bash
uv sync --frozen --extra production --extra release
uv run --no-sync python production/predict.py --inputs /path/to/input_manifest.csv --model /path/to/production.onnx --output runs/inference --provider cpu
```

The model must be a self-contained local ONNX file. It is neither downloaded nor copied into the output directory. Use a new output directory for each run.

The input manifest has columns `time,tile,mod02,mod09,mod35`; see `examples/production_inputs.csv`. Timestamps require a UTC offset and whole-minute precision. Each time–tile pair must be unique. Relative paths are resolved against the manifest directory.

Inputs are already calibrated and co-registered 1200 × 1200 MODIS sinusoidal NetCDF tiles with CF scale, offset, and missing-value attributes:

| File field | Variables |
|---|---|
| `mod02` | `/GeometricCorrection/DataSet_1000_{1,2,3,4,5,7,8}`; `/AngleData/{SolarZenith,SolarAzimuth,ViewZenith,ViewAzimuth}Angle` in degrees |
| `mod09` | `sur_refl_b01,b02,b03,b04,b05,b07` from the appropriate MOD09A1 composite period |
| `mod35` | `/GeometricCorrection/Cloud_Mask_b0`; lower three bits equal to 7 indicate high-confidence clear sky |

Features comprise seven TOA bands divided by the cosine of solar zenith angle, six surface-reflectance bands, four angle sines, four angle cosines, and one clear-sky flag. Same-time neighboring tiles provide a 10-pixel halo. The ONNX input is float32 `[N,22,120,120]`; its output is `[N,2,100,100]`, with AOD followed by IMS.

A block is skipped if any channel is entirely NaN. Remaining NaNs become zero before inference; missing central pixels in the first input band are restored in the output. Fixed-batch models use zero padding for the last batch and discard padded outputs.

Intermediate AOD/PROB_EE tiles use `YYYY/DDD/YYYYDDDHHMM.HxxVyy.nc`. Values are packed as uint16 with scale 0.0001 and fill value 65535; zero is valid. Quantization rounds to the nearest integer, with ties to even. A run manifest records model, input-manifest, and output SHA-256 hashes. Equivalence of this inference path to historical production outputs has not been verified with production weights.

For CUDA, use a separate environment with a compatible `onnxruntime-gpu` installation in place of `onnxruntime`, and select `--provider cuda --device-id 0`. CPU and GPU packages provide the same module and should not be installed together. CUDA execution has not been tested.

## Monthly release

The release workflow uses the 2020 global configuration and expects 318 MOD44W.061 `seven_class` HDF4 mask tiles. Existing per-overpass outputs may be used without repeating inference.

```bash
uv sync --frozen --extra release
uv run --no-sync python production/build_release.py inventory --source runs/inference/2020 --database runs/work/state.sqlite
uv run --no-sync python production/build_release.py inventory-masks --mod44w /path/to/MOD44W --database runs/work/state.sqlite
uv run --no-sync python production/build_release.py direct-normalize --source runs/inference/2020 --mod44w /path/to/MOD44W --database runs/work/state.sqlite --output runs/SEDLA --year 2020 --release-time 2026-10-10T00:00:00Z --license "CC BY 4.0"
uv run --no-sync python production/build_release.py build-manifests --source runs/inference/2020 --mod44w /path/to/MOD44W --database runs/work/state.sqlite --output runs/SEDLA --release-time 2026-10-10T00:00:00Z --license "CC BY 4.0"
uv run --no-sync python validation/check_release.py runs/SEDLA
```

Replace the example release timestamp and data license with the intended release values, using the same values in both commands. Outputs follow `data/2020/MM/SEDLA.MYYYYMM.HxxVyy.001.nc` and contain `time,x,y,crs,AOD,IMS`. Definite-ocean pixels are masked, empty overpasses are omitted, retained packed values are preserved, and times are sorted.

Completed files can be reused when inputs and release metadata are unchanged. Use a new database and output directory if source files or masks change.

## Product examples

```bash
uv run --no-sync python examples/read_product.py /path/to/SEDLA.M202006.H21V02.001.nc --time-index 0
uv sync --frozen --extra release-visualization
uv run --no-sync python examples/build_all_valid_annual_mean.py --release-root /path/to/SEDLA --work-root runs/annual --workers 2
uv run --no-sync python examples/render_annual_mean_thumbnail.py --input runs/annual/SEDLA.2020.AllValid.AnnualMeanAOD.001.nc --output runs/annual.png --vmax 0.6
```

The reader masks fill values before scaling. IMS=0 remains valid. Optional `--ims-threshold 0.5` retains values strictly above the threshold. Annual means require the complete 2020 release and its manifests; aggregation proceeds from overpasses to days, months, and year, followed by 12 × 12 spatial downsampling. Missing periods are not treated as zero.

## Cloud and snow/ice screening

`examples/filter_cloud_snow.py` screens a SEDLA monthly file with the `AOD_QA` flags of [MCD19A2.061](https://doi.org/10.5067/MODIS/MCD19A2.061), which uses the same 1 km sinusoidal grid. Provide the MCD19A2 HDF files of the same tile and month, plus the adjacent days for overpasses near 00 UTC at month boundaries.

```bash
uv sync --frozen --extra release
uv run --no-sync python examples/filter_cloud_snow.py /path/to/SEDLA.M202007.H27V05.001.nc --mcd19a2 /path/to/MCD19A2/h27v05 --output runs/SEDLA.M202007.H27V05.001.filtered.nc
```

Each overpass is paired with the nearest Terra layer within 10 minutes. Pixels with a clear cloud mask (bits 0–2 = `001`) over land (bits 3–4 = `00`) are retained; `--include-possibly-cloudy` also accepts cloud mask `010`. All other pixels, and overpasses without a matching Terra layer, are set to 65535 in AOD and IMS. Retained values and the file structure are unchanged. The command prints the number of matched overpasses and the retained fraction.

## Tests

```bash
uv sync --frozen --extra production --extra release --extra test --extra inference-test
uv run --no-sync python -m pytest -q
```

ONNX interface tests use parameter-free graphs generated in memory and do not require production weights.
