# Testing Strategy

## Unit and CLI Tests

```bash
python -m pytest -m "not integration" -v
```

These tests do not load the real model. They cover configuration validation, angle geometry, direction and vertex-order invariance, threshold boundaries, model/label invariants with fakes, multi-class filtering, annotation immutability, image/video dispatch, output files, frame timestamps, and error paths.

## Model Integration Test

```bash
python -m pytest -m integration -v
```

This test loads the `.pt` file referenced by `config.yaml` and verifies task `obb`, target class ID `0`, and label `oxygen_cylinder`. It skips only when the configured weight file is absent.

## Full Verification

```bash
python -m pytest -v
python -m compileall -q obb_tilt_detector.py infer.py tests
```

No labeled evaluation dataset is present in this repository, so accuracy, recall, and operational tilt-threshold calibration are not measured by the automated suite.
