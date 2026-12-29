# SEDLA

Code for ONNX inference, monthly product generation, validation of the 2020 SEDLA product, and product-use examples.

## Contents

- `production/`: inference from existing MODIS grid tiles and monthly NetCDF generation.
- `validation/`: the complete 2020 matchup table, accuracy metrics, and product checks.
- `examples/`: product reading, cloud and snow/ice screening with MCD19A2, an input-manifest template, and annual-mean visualization.
- `src/` and `tests/`: shared implementation and automated tests.

## Quick start

Use Python 3.13 and run commands from the repository root:

```bash
uv sync --frozen --extra plot
uv run --no-sync python validation/recompute_metrics.py validation/matchups_2020.csv.gz --output runs/validation --plot
uv run --no-sync python examples/read_product.py /path/to/SEDLA.M202006.H21V02.001.nc --time-index 0
```

The compressed [2020 matchup table](validation/matchups_2020.csv.gz) contains 97,062 independent site–overpass events and is read directly by the validation scripts. A SHA-256 checksum is supplied alongside it.

## Scope

Production starts from calibrated, co-registered MODIS sinusoidal NetCDF tiles. Raw MODIS-to-tile conversion, training code, network definitions, and model weights are not included. Inference requires a separately supplied local ONNX file.

Validation covers 2020 event-level accuracy. The error is satellite AOD minus AERONET AOD; the expected-error envelope is `±(0.05 + 0.15 × AERONET AOD)`. No IMS screening is applied by default.

AERONET values in the matchup table are derived from [AERONET](https://aeronet.gsfc.nasa.gov/) Version 3 Level 1.5 AOD, interpolated to 550 nm and averaged within ±30 min of the overpass; original AERONET files are not redistributed. Use of these values is subject to the [AERONET data usage policy](https://aeronet.gsfc.nasa.gov/new_web/data_usage.html).

See [Usage](docs/USAGE.md) for input schemas, production commands, and full-table validation. See [Rights](RIGHTS.md) for licensing status.

SEDLA files include pixels under cloud and over snow or ice, which should be screened before analysis; see [Cloud and snow/ice screening](docs/USAGE.md#cloud-and-snowice-screening). The validation table uses unscreened pixels: 82.1% of 54,577 matchups fall within the expected error. With screening, 85.0% of the remaining 50,536 matchups do. Fully cloud-covered scenes have no AERONET reference.
