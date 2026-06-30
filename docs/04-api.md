# API

## Core Python API

```python
detector = OBBTiltDetector.from_config("config.yaml")
detections = detector.detect(frame_or_path)
annotated = detector.annotate(frame, detections)
```

`detect()` returns `list[TiltDetection]`. Each record exposes:

- `class_id`, `label`, and `confidence`;
- four-point `polygon`;
- `center`, `width`, and `height` from the OBB result;
- `tilt_angle_degrees` in `[0, 90]`;
- `is_tilted`.

`TiltDetection.to_dict()` returns JSON-compatible Python values. `annotate()` returns a copied image and does not modify its input.

Configuration failures raise `ConfigurationError`. Invalid task, labels, or OBB results raise `ModelValidationError`.

## CLI

```text
python infer.py --source PATH [--config PATH] [--output-dir PATH]
```

- `--source` is a required image or video file.
- `--config` defaults to `config.yaml` beside `infer.py`.
- `--output-dir` overrides `output.directory`.
- Success exits with `0`; validated application errors exit with `2`.

## JSON Output

Both media types include `source_type`, absolute `source` and `output` paths, `target_label`, and `tilt_threshold_degrees`.

Image JSON adds image dimensions and `detections`. Video JSON adds width, height, FPS, and `frames`; each frame contains a zero-based `frame_index`, `timestamp_ms`, and `detections`.
