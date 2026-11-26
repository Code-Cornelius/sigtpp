# Tests

## Structure

```text
tests_src/
|- test_data/         # Dataset loaders and data-contract tests
|- test_data_types/   # Config and metric data-type tests
|- test_generators/   # Synthetic generator tests
|- test_metrics/      # Metric correctness tests
|- test_nn/           # Architecture, training, and registry tests
|- test_utils/        # Utility and preprocessing tests
|- conftest.py
`- test_*.py          # Standalone top-level tests
```

## CI

The [GitHub Actions workflow](../.github/workflows/tests.yml) runs both test suites on Python 3.8 with CPU-only Torch 1.12.1.

```bash
PYTHONPATH=src:. python -m pytest tests_src/ sigtpp_minimal/tests/ -v --tb=long
```

CI omits Signatory and `tick`. Tests guarded by `pytest.importorskip` skip when the required package is unavailable. The long-path test runs on Windows.

## Run locally

```bash
# Linux/macOS
PYTHONPATH=src:. python -m pytest tests_src/ sigtpp_minimal/tests/ -v

# Windows PowerShell
$env:PYTHONPATH="src;."
python -m pytest tests_src/ sigtpp_minimal/tests/ -v
```

Install the test dependencies from the workflow. EasyTPP tests import `datasets` and the Wasserstein test imports `ot` from POT during collection. Add `-rs` to see why tests were skipped.

## Smoke tests

`pytest.ini` deselects smoke tests by default. The [dataset and model smoke tests](test_nn/test_smoke_dataset_model_matrix.py) train for a few steps. Run them in the full experiment environment.

```bash
PYTHONPATH=src:. python -m pytest tests_src/ -m smoke -v
```
