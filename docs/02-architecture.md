# Architecture

## Modules

- `obb_tilt_detector.py` is the reusable core. It loads and validates YAML, loads the Ultralytics model, validates OBB task and labels, runs target-filtered inference, computes long-axis tilt, and returns stable detection records. Annotation is optional and does not mutate the source frame.
- `infer.py` is the demonstration adapter. It identifies image or video files, invokes the core, and writes annotated media and JSON.
- `config.yaml` owns the model path, target label, inference settings, tilt threshold, and output settings.

## Data Flow

```text
config.yaml -> validated DetectorConfig -> validated OBB model
media frame -> target-filtered OBB inference -> polygon long axis
            -> 0..90 degree tilt -> threshold classification
            -> TiltDetection -> annotation + JSON
```

For video, frames are decoded, inferred, annotated, and written one at a time. Frame records are streamed into the JSON array so decoded frames and all detections are not retained in memory.

## Model Invariants

- Runtime `model.task` must equal `obb`.
- The configured label must occur exactly once in normalized `model.names`.
- Additional model labels are allowed and filtered out.
- Every inference result must contain an OBB result container with consistent polygon, `xywhr`, confidence, and class arrays.

Validation raises explicit exceptions; it does not use Python `assert`, which can be disabled with optimization mode.
