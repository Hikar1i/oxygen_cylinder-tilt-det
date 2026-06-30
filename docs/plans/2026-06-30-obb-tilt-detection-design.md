# OBB Target Tilt Detection Design

## Goal

Build a reusable inference component that loads an Ultralytics OBB model, detects one configured target class, and classifies each oriented bounding box as upright or tilted from its unsigned long-axis deviation from image vertical. Provide one demonstration CLI for image and video inputs, with annotated media and structured JSON outputs.

## Scope

The first version supports Ultralytics `.pt` models through the Ultralytics Python API. The checked-in default configuration targets the supplied YOLO11l-OBB weights and the `oxygen_cylinder` class. The core algorithm is generic: another OBB model and target label can be selected through configuration without changing Python code.

Direct ONNX Runtime inference, stream inputs, camera inputs, tracking, temporal smoothing, and perspective correction are outside this version.

## Verified Model Facts

The supplied ONNX export metadata records:

- Ultralytics version `8.4.6`;
- task `obb`;
- input size `[960, 960]`;
- class mapping `{0: "oxygen_cylinder"}`;
- export without embedded NMS.

The runtime implementation will use the corresponding `.pt` weights. It will validate runtime model properties rather than trusting filenames or the companion X-AnyLabel configuration.

## Architecture

### `obb_tilt_detector.py`

This is the reusable core module. It owns:

- YAML configuration loading and value validation;
- Ultralytics model loading;
- model task and target-label validation;
- inference for a path or an in-memory image frame;
- filtering to the configured target class;
- long-axis tilt calculation from OBB polygon vertices;
- conversion of each detection to a stable, serializable result structure;
- optional annotation of a frame from detection results.

The public interface is centered on `OBBTiltDetector.from_config(path)` and `OBBTiltDetector.detect(source)`. Callers receive detection records rather than Ultralytics result objects, so the internal inference library does not leak into downstream code.

### `infer.py`

This is the demonstration CLI. It accepts a configuration path, a source path, and an optional output-directory override. It detects whether the source is an image or video, invokes the core detector, and writes:

- an annotated image plus one JSON document for an image input;
- an annotated video plus one JSON document containing frame results for a video input.

Video processing is frame-by-frame and does not retain decoded frames in memory. JSON output is written through a temporary file and atomically renamed after successful completion, preventing a partial file from appearing as a successful result.

### `config.yaml`

The default external configuration contains:

```yaml
model:
  path: models/oxygen_cylinder_det_260629_02_yolo11l_s960_e200/oxygen_cylinder_det_260629_02_yolo11l_s960_e200.pt
  target_label: oxygen_cylinder

inference:
  confidence: 0.30
  iou_threshold: 0.45
  image_size: 960
  device: null

tilt:
  threshold_degrees: 15.0

output:
  directory: outputs
  video_codec: mp4v
  draw_labels: true
```

Relative paths in the configuration are resolved relative to the configuration file. `device: null` delegates device selection to Ultralytics; users may select values accepted by Ultralytics, such as `cpu` or `0`.

## Model Validation

Model validation occurs once during detector construction and fails before inference when an invariant is not met:

1. The loaded model task must equal `obb`.
2. `model.names` is normalized to an integer-to-string mapping.
3. The configured `target_label` must occur exactly once in that mapping.

Models may contain additional classes. Their detections are filtered out. Validation uses explicit exceptions, including a dedicated `ModelValidationError`, rather than the Python `assert` statement because optimization mode can remove assertions.

Each inference call additionally requires an OBB result container. A model or backend returning ordinary axis-aligned boxes is treated as invalid rather than silently producing an angle.

## Tilt Calculation

The algorithm does not use the raw `xywhr` rotation value because its meaning depends on the model library's width/height and angle conventions.

For each four-point OBB polygon:

1. Compute the four adjacent edge vectors and their squared lengths.
2. Select a longest edge as the object's long-axis direction.
3. For that vector `(dx, dy)`, calculate `degrees(atan2(abs(dx), abs(dy)))`.
4. Normalize numerical boundary values to the inclusive range `0` through `90` degrees.
5. Classify the detection as tilted when `tilt_angle >= threshold_degrees`.

The result is direction-independent: vertical is `0` degrees, and horizontal is `90` degrees. Reversing the edge direction or changing the starting vertex does not change the result.

The method assumes the target's physical orientation follows the OBB long axis. It is not meaningful for approximately square targets, and it measures image-plane tilt rather than a perspective-corrected physical-world angle.

## Result Contract

Each detection record contains:

- `class_id` and `label`;
- `confidence`;
- `polygon`, containing four image-coordinate points;
- `center`, `width`, and `height` as reported by the OBB result;
- `tilt_angle_degrees` in the range `0` through `90`;
- `is_tilted`.

Image JSON includes source metadata and a `detections` array. Video JSON additionally includes video metadata and a `frames` array; each frame entry contains the zero-based frame index, timestamp in milliseconds, and detections. An input with no matching detections produces valid output media and an empty detection array.

Annotations use the OBB polygon rather than an axis-aligned box. Upright and tilted detections use distinct colors, and labels show the configured class, confidence, angle, and status.

## Error Handling

Configuration errors, missing files, unsupported or unreadable media, invalid model metadata, unavailable output codecs, and inference failures produce a concise error and a non-zero CLI exit status. Input media and model files are never modified. Failed output operations clean up their temporary files.

Configuration validation requires:

- a non-empty model path and target label;
- confidence and IoU values in the inclusive range `[0, 1]`;
- a positive image size;
- a tilt threshold in the range `(0, 90]`;
- a four-character video codec.

## Testing

Unit tests isolate the deterministic parts of the core:

- vertical, left-tilted, right-tilted, and horizontal polygons;
- vertex-order and long-edge selection invariance;
- equality at the tilt threshold;
- invalid configuration values;
- non-OBB model rejection;
- missing, duplicated, and valid target labels;
- filtering detections from other model classes;
- JSON-compatible result conversion.

CLI tests exercise image and video dispatch, output naming, empty detections, and error exit codes using lightweight test doubles. A separately marked integration test loads the supplied `.pt` file and verifies its OBB task and `oxygen_cylinder` label. This keeps the normal unit suite fast while still allowing the actual weights to be checked in a configured environment.

## Documentation Impact

Implementation updates will be made to:

- `README.md` for installation and quick-start usage;
- `docs/01-project-background.md` for verified purpose and success criteria;
- `docs/02-architecture.md` for module boundaries and data flow;
- `docs/04-api.md` for core Python and CLI contracts;
- `docs/06-testing-strategy.md` for test commands and integration-test requirements;
- `docs/08-environments.md` for local setup and execution;
- `docs/09-known-issues.md` for the image-plane and elongated-target limitations.

No database or deployment behavior is introduced.
