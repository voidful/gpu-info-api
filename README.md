# GPU Info API

GPU specifications are extracted from Wikipedia tables for NVIDIA, AMD and
Intel. The [bundled file](gpu.json) is a snapshot. The
[scheduled export](https://raw.githubusercontent.com/voidful/gpu-info-api/gpu-data/gpu.json)
is built separately and can have different keys, columns or units.

[Dependencies](requirements.txt) · [Tests](tests)

## Reconcile snapshot counts

The [previous bundled snapshot](https://github.com/voidful/gpu-info-api/blob/d565b3484b7691bd8aa78f6113d137520bceeecc/gpu.json)
had 1,685 rows. Removing three placeholders (`AMD_nan_154`, `AMD_nan_164`,
`AMD_nan_180`) left 1,682 unchanged records. The three rows had no usable
value beyond the vendor. These are record counts, not counts of distinct
GPU designs.

To compare your own export with an older one, run
`python validators.py gpu.json --compare previous.json`. It validates
the current snapshot and prints JSON with the counts and sorted lists of
added, removed and changed keys. The older file may contain incomplete
records. A renamed key appears as a removal and an addition.

## Look up a model

From a checkout, run this Python-only lookup. The result is a JSON object
keyed by the original identifiers.

```bash
python lookup.py "GeForce RTX 4070" --exact
python lookup.py 4070 --limit 5
```

The bundled snapshot contains this subset of the first match.

```json
{
  "NVIDIA_AD104-250": {
    "Vendor": "NVIDIA",
    "Model name": "GeForce RTX 4070",
    "Memory Size (GiB)": 12
  }
}
```

Use the following commands to inspect a separate copy of the scheduled export.

```bash
curl -fL https://raw.githubusercontent.com/voidful/gpu-info-api/gpu-data/gpu.json -o latest.json
python lookup.py "GeForce RTX 4070" --file latest.json --exact
```

Model names may appear in `Model`, `Model name` or a vendor-specific column.
A single name can match more than one chip or board variant. Inspect the
returned keys and keep units such as GiB, GB and MiB with their values.
Historical exports can contain string placeholders such as `"nan"`.
The search ignores empty identities and returns exit status 1 for no match.

## Validate a file

Install the dependencies below and run `python validators.py gpu.json`
or replace the filename with a local sample. A small file may contain just
one record. Each record must have a nonempty string `Vendor` and a usable
model name or codename. Missing identities, duplicate JSON keys and invalid
JSON cause a nonzero exit. Schema validation cannot verify the accuracy of
hardware specifications. The generator additionally checks a minimum
record count to detect incomplete scrapes.

## Inspiration and credits

This project draws on [owensgroup/gpustats](https://github.com/owensgroup/gpustats).

## Development

### Running the Script

The `update.py` script fetches GPU data from Wikipedia and generates the `gpu.json` file.

#### Installation

Install dependencies using:
```bash
pip install -r requirements.txt
```

#### Basic Usage

```bash
# Standard run - fetches data and creates gpu.json
python update.py

# Dry run - validates data without writing file
python update.py --dry-run

# Custom output path
python update.py -o custom_output.json

# Debug mode with detailed logging
python update.py --log-level DEBUG
```

### Testing

Run the test suite to verify functionality:

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=. -v
```

### Features

The refactored codebase includes:

- ✅ **Comprehensive error handling** with retry logic for network failures
- ✅ **Professional logging** to both console and file (`gpu_info_api.log`)
- ✅ **Data validation** at multiple stages to ensure quality
- ✅ **Automated testing** with 19 unit tests
- ✅ **Type hints** throughout for better code safety
- ✅ **CLI arguments** for flexible usage
- ✅ **Graceful degradation** - continues if one vendor fails

## Contributing

If you'd like to contribute to this project or have any suggestions, feel free to open an issue or submit a pull
request. We appreciate any feedback and assistance in improving the quality and accuracy of the GPU information provided
by this API.