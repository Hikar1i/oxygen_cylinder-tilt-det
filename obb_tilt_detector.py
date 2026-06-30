"""Reusable long-axis tilt detection for Ultralytics OBB models."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


class ConfigurationError(ValueError):
    """Raised when the external detector configuration is invalid."""


class ModelValidationError(RuntimeError):
    """Raised when a loaded model cannot provide valid OBB target results."""


@dataclass(frozen=True)
class DetectorConfig:
    """Validated settings consumed by :class:`OBBTiltDetector`."""

    model_path: Path
    target_label: str
    confidence: float = 0.30
    iou_threshold: float = 0.45
    image_size: int = 960
    device: str | int | None = None
    tilt_threshold_degrees: float = 15.0
    output_directory: Path = Path("outputs")
    video_codec: str = "mp4v"
    draw_labels: bool = True


@dataclass(frozen=True)
class TiltDetection:
    """One target OBB and its direction-independent image-plane tilt."""

    class_id: int
    label: str
    confidence: float
    polygon: tuple[tuple[float, float], ...]
    center: tuple[float, float]
    width: float
    height: float
    tilt_angle_degrees: float
    is_tilted: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""

        return {
            "class_id": int(self.class_id),
            "label": self.label,
            "confidence": float(self.confidence),
            "polygon": [[float(x), float(y)] for x, y in self.polygon],
            "center": [float(self.center[0]), float(self.center[1])],
            "width": float(self.width),
            "height": float(self.height),
            "tilt_angle_degrees": float(self.tilt_angle_degrees),
            "is_tilted": bool(self.is_tilted),
        }


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{name} must be a YAML mapping")
    return value


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigurationError(f"{name} must be finite")
    return value


def _resolve_path(value: Any, base_directory: Path, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{name} must be a non-empty path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_directory / path
    return path.resolve()


def _validate_config(config: DetectorConfig) -> None:
    if not config.model_path.is_file():
        raise ConfigurationError(f"Model file not found: {config.model_path}")
    if config.model_path.suffix.lower() != ".pt":
        raise ConfigurationError("model.path must reference Ultralytics .pt weights")
    if not config.target_label.strip():
        raise ConfigurationError("model.target_label must be non-empty")
    if not 0.0 <= config.confidence <= 1.0:
        raise ConfigurationError("inference.confidence must be in [0, 1]")
    if not 0.0 <= config.iou_threshold <= 1.0:
        raise ConfigurationError("inference.iou_threshold must be in [0, 1]")
    if (
        isinstance(config.image_size, bool)
        or not isinstance(config.image_size, int)
        or config.image_size <= 0
    ):
        raise ConfigurationError("inference.image_size must be a positive integer")
    if config.device is not None and (
        isinstance(config.device, bool) or not isinstance(config.device, (str, int))
    ):
        raise ConfigurationError("inference.device must be null, a string, or an integer")
    if not 0.0 < config.tilt_threshold_degrees <= 90.0:
        raise ConfigurationError("tilt.threshold_degrees must be in (0, 90]")
    if len(config.video_codec) != 4:
        raise ConfigurationError("output.video_codec must contain exactly four characters")
    if not isinstance(config.draw_labels, bool):
        raise ConfigurationError("output.draw_labels must be true or false")


def load_config(path: str | Path) -> DetectorConfig:
    """Load and validate detector settings from a YAML file."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc

    root = _require_mapping(raw, "configuration")
    model = _require_mapping(root.get("model"), "model")
    inference = _require_mapping(root.get("inference", {}), "inference")
    tilt = _require_mapping(root.get("tilt", {}), "tilt")
    output = _require_mapping(root.get("output", {}), "output")

    target_label = model.get("target_label")
    if not isinstance(target_label, str):
        raise ConfigurationError("model.target_label must be a string")
    image_size = inference.get("image_size", 960)
    if isinstance(image_size, bool) or not isinstance(image_size, int):
        raise ConfigurationError("inference.image_size must be a positive integer")
    codec = output.get("video_codec", "mp4v")
    if not isinstance(codec, str):
        raise ConfigurationError("output.video_codec must be a string")

    config = DetectorConfig(
        model_path=_resolve_path(model.get("path"), config_path.parent, "model.path"),
        target_label=target_label.strip(),
        confidence=_require_number(inference.get("confidence", 0.30), "inference.confidence"),
        iou_threshold=_require_number(
            inference.get("iou_threshold", 0.45), "inference.iou_threshold"
        ),
        image_size=image_size,
        device=inference.get("device"),
        tilt_threshold_degrees=_require_number(
            tilt.get("threshold_degrees", 15.0), "tilt.threshold_degrees"
        ),
        output_directory=_resolve_path(
            output.get("directory", "outputs"), config_path.parent, "output.directory"
        ),
        video_codec=codec,
        draw_labels=output.get("draw_labels", True),
    )
    _validate_config(config)
    return config


def calculate_tilt_angle(polygon: Sequence[Sequence[float]]) -> float:
    """Calculate the unsigned OBB long-axis deviation from image vertical."""

    points = np.asarray(polygon, dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("polygon must contain four finite (x, y) points")
    edges = np.roll(points, -1, axis=0) - points
    lengths_squared = np.einsum("ij,ij->i", edges, edges)
    if float(lengths_squared.max()) <= 0.0:
        raise ValueError("polygon must contain a non-zero edge")
    dx, dy = edges[int(np.argmax(lengths_squared))]
    angle = math.degrees(math.atan2(abs(float(dx)), abs(float(dy))))
    return min(90.0, max(0.0, angle))


def classify_tilt(angle_degrees: float, threshold_degrees: float) -> bool:
    """Return whether an angle reaches the configured tilt threshold."""

    return angle_degrees >= threshold_degrees


def _load_ultralytics_model(model_path: str):
    from ultralytics import YOLO

    return YOLO(model_path)


def _normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, Mapping):
        normalized: dict[int, str] = {}
        for class_id, label in names.items():
            if isinstance(class_id, bool) or not isinstance(class_id, int):
                raise ModelValidationError("model.names keys must be integer class IDs")
            if not isinstance(label, str) or not label:
                raise ModelValidationError("model.names values must be non-empty strings")
            normalized[class_id] = label
        return normalized
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if not all(isinstance(label, str) and label for label in names):
            raise ModelValidationError("model.names values must be non-empty strings")
        return dict(enumerate(names))
    raise ModelValidationError("model.names must be a class mapping or sequence")


def _to_numpy(value: Any) -> np.ndarray:
    for method_name in ("detach", "cpu"):
        method = getattr(value, method_name, None)
        if callable(method):
            value = method()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    return np.asarray(value)


class OBBTiltDetector:
    """Validate an OBB model and detect tilt for one configured target label."""

    @classmethod
    def from_config(cls, path: str | Path) -> "OBBTiltDetector":
        return cls(load_config(path))

    def __init__(
        self,
        config: DetectorConfig,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        _validate_config(config)
        self.config = config
        loader = model_loader or _load_ultralytics_model
        try:
            self.model = loader(str(config.model_path))
        except Exception as exc:
            raise ModelValidationError(f"Unable to load model {config.model_path}: {exc}") from exc

        task = getattr(self.model, "task", None)
        if task != "obb":
            raise ModelValidationError(f"Expected an OBB model, got task={task!r}")
        self.names = _normalize_names(getattr(self.model, "names", None))
        matches = [
            class_id for class_id, label in self.names.items() if label == config.target_label
        ]
        if len(matches) != 1:
            raise ModelValidationError(
                f"Target label {config.target_label!r} must occur exactly once in model.names; "
                f"available labels: {list(self.names.values())}"
            )
        self.target_class_id = matches[0]

    def detect(self, source: str | Path | np.ndarray) -> list[TiltDetection]:
        """Run inference and return only detections for the configured target label."""

        predict_kwargs: dict[str, Any] = {
            "source": str(source) if isinstance(source, Path) else source,
            "conf": self.config.confidence,
            "iou": self.config.iou_threshold,
            "imgsz": self.config.image_size,
            "classes": [self.target_class_id],
            "verbose": False,
        }
        if self.config.device is not None:
            predict_kwargs["device"] = self.config.device
        results = list(self.model.predict(**predict_kwargs))
        if len(results) != 1:
            raise ModelValidationError(f"Expected one inference result, got {len(results)}")
        obb = getattr(results[0], "obb", None)
        if obb is None:
            raise ModelValidationError("Model did not return an OBB result container")

        polygons = _to_numpy(obb.xyxyxyxy)
        xywhr = _to_numpy(obb.xywhr)
        confidences = _to_numpy(obb.conf).reshape(-1)
        class_ids = _to_numpy(obb.cls).reshape(-1)
        count = len(class_ids)
        if polygons.shape != (count, 4, 2) or xywhr.shape != (count, 5):
            raise ModelValidationError("OBB result tensors have unexpected shapes")
        if len(confidences) != count:
            raise ModelValidationError("OBB result tensors have inconsistent lengths")

        detections: list[TiltDetection] = []
        for polygon, box, confidence, raw_class_id in zip(
            polygons, xywhr, confidences, class_ids
        ):
            class_id = int(raw_class_id)
            if class_id != self.target_class_id:
                continue
            angle = calculate_tilt_angle(polygon)
            detections.append(
                TiltDetection(
                    class_id=class_id,
                    label=self.names[class_id],
                    confidence=float(confidence),
                    polygon=tuple((float(x), float(y)) for x, y in polygon),
                    center=(float(box[0]), float(box[1])),
                    width=float(box[2]),
                    height=float(box[3]),
                    tilt_angle_degrees=angle,
                    is_tilted=classify_tilt(angle, self.config.tilt_threshold_degrees),
                )
            )
        return detections

    def annotate(
        self,
        frame: np.ndarray,
        detections: Sequence[TiltDetection],
    ) -> np.ndarray:
        """Return a copy of a frame annotated with OBB polygons and tilt states."""

        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("frame must be a color image array")
        annotated = frame.copy()
        for detection in detections:
            color = (0, 0, 255) if detection.is_tilted else (0, 180, 0)
            points = np.rint(np.asarray(detection.polygon)).astype(np.int32)
            cv2.polylines(annotated, [points], True, color, 2, cv2.LINE_AA)
            if self.config.draw_labels:
                state = "TILTED" if detection.is_tilted else "UPRIGHT"
                label = (
                    f"{detection.label} {detection.confidence:.2f} "
                    f"{detection.tilt_angle_degrees:.1f}deg {state}"
                )
                x = max(0, int(points[:, 0].min()))
                y = max(18, int(points[:, 1].min()) - 6)
                cv2.putText(
                    annotated,
                    label,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        return annotated


__all__ = [
    "ConfigurationError",
    "DetectorConfig",
    "ModelValidationError",
    "OBBTiltDetector",
    "TiltDetection",
    "calculate_tilt_angle",
    "classify_tilt",
    "load_config",
]
