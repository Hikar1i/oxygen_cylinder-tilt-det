# Testing Strategy

Install the declared project and test dependencies into the established Conda environment without creating a project virtual environment:

```bash
conda activate cu12-dev
uv pip install --python "$CONDA_PREFIX/bin/python" -r pyproject.toml --group dev
```

## Unit and CLI Tests

```bash
conda run -n cu12-dev python -m pytest -m "not integration" -v
```

These tests do not load the real model. They cover configuration validation, angle geometry, direction and vertex-order invariance, threshold boundaries, model/label invariants with fakes, multi-class filtering, annotation immutability, image/video dispatch, output files, frame timestamps, and error paths.

## Model Integration Test

```bash
conda run -n cu12-dev python -m pytest -m integration -v
```

This test loads the `.pt` file referenced by `config.yaml` and verifies task `obb`, target class ID `0`, and label `oxygen_cylinder`. It skips only when the configured weight file is absent.

## Full Verification

```bash
conda run -n cu12-dev python -m pytest -v
conda run -n cu12-dev python -m compileall -q obb_tilt_detector.py infer.py tests
uv lock --check
```

No labeled evaluation dataset is present in this repository, so accuracy, recall, and operational tilt-threshold calibration are not measured by the automated suite.
