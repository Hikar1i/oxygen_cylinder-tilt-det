from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from obb_tilt_detector import (
    ConfigurationError,
    DetectorConfig,
    ModelValidationError,
    OBBTiltDetector,
    TiltDetection,
    calculate_tilt_angle,
    classify_tilt,
    load_config,
)


DEFAULT_CONFIG = {
    "model": {"path": "model.pt", "target_label": "oxygen_cylinder"},
    "inference": {
        "confidence": 0.3,
        "iou_threshold": 0.45,
        "image_size": 960,
        "device": None,
    },
    "tilt": {"threshold_degrees": 15.0},
    "output": {
        "directory": "outputs",
        "video_codec": "mp4v",
        "draw_labels": True,
    },
}


def write_config(tmp_path: Path, override=None) -> Path:
    data = deepcopy(DEFAULT_CONFIG)
    if override is not None:
        section, key, value = override
        data[section][key] = value
    (tmp_path / "model.pt").touch()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def make_config(tmp_path: Path, target_label: str = "oxygen_cylinder") -> DetectorConfig:
    model_path = tmp_path / "model.pt"
    model_path.touch()
    return DetectorConfig(
        model_path=model_path,
        target_label=target_label,
        output_directory=tmp_path / "outputs",
    )


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class FakeModel:
    def __init__(self, *, task="obb", names=None, obb=None):
        self.task = task
        self.names = {0: "oxygen_cylinder"} if names is None else names
        self.obb = obb
        self.predict_kwargs = None

    def predict(self, **kwargs):
        self.predict_kwargs = kwargs
        return [SimpleNamespace(obb=self.obb)]


def make_fake_obb(class_ids=(0,)):
    count = len(class_ids)
    polygons = [
        [[10.0, 5.0], [14.0, 5.0], [14.0, 25.0], [10.0, 25.0]]
        for _ in range(count)
    ]
    xywhr = [[12.0, 15.0, 4.0, 20.0, 0.0] for _ in range(count)]
    return SimpleNamespace(
        xyxyxyxy=FakeTensor(polygons),
        xywhr=FakeTensor(xywhr),
        conf=FakeTensor([0.9] * count),
        cls=FakeTensor(class_ids),
    )


def test_load_config_resolves_relative_paths(tmp_path):
    config = load_config(write_config(tmp_path))
    assert config.model_path == (tmp_path / "model.pt").resolve()
    assert config.output_directory == (tmp_path / "outputs").resolve()
    assert config.target_label == "oxygen_cylinder"
    assert config.tilt_threshold_degrees == 15.0


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("inference", "confidence", -0.1),
        ("inference", "confidence", 1.1),
        ("inference", "iou_threshold", -0.1),
        ("inference", "iou_threshold", 1.1),
        ("inference", "image_size", 0),
        ("tilt", "threshold_degrees", 0),
        ("tilt", "threshold_degrees", 91),
        ("output", "video_codec", "bad"),
        ("model", "target_label", ""),
    ],
)
def test_load_config_rejects_invalid_values(tmp_path, section, key, value):
    with pytest.raises(ConfigurationError):
        load_config(write_config(tmp_path, (section, key, value)))


def test_load_config_rejects_missing_model(tmp_path):
    path = write_config(tmp_path)
    (tmp_path / "model.pt").unlink()
    with pytest.raises(ConfigurationError, match="Model file not found"):
        load_config(path)


@pytest.mark.parametrize(
    ("polygon", "expected"),
    [
        ([[0, 0], [2, 0], [2, 10], [0, 10]], 0.0),
        ([[0, 0], [10, 0], [10, 2], [0, 2]], 90.0),
    ],
)
def test_calculate_tilt_angle_cardinal_axes(polygon, expected):
    assert calculate_tilt_angle(polygon) == pytest.approx(expected)


@pytest.mark.parametrize("degrees", [-30.0, 30.0])
def test_calculate_tilt_angle_ignores_direction(degrees):
    radians = np.deg2rad(degrees)
    long_axis = np.array([np.sin(radians), np.cos(radians)]) * 20
    short_axis = np.array([long_axis[1], -long_axis[0]]) / 5
    polygon = np.array([short_axis, -short_axis, -short_axis + long_axis, short_axis + long_axis])
    assert calculate_tilt_angle(polygon) == pytest.approx(30.0)


def test_calculate_tilt_angle_is_invariant_to_vertex_order():
    polygon = np.array([[0, 0], [2, 0], [2, 10], [0, 10]], dtype=float)
    assert calculate_tilt_angle(np.roll(polygon, 2, axis=0)) == pytest.approx(0.0)
    assert calculate_tilt_angle(polygon[::-1]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "polygon",
    [
        [[0, 0], [1, 1]],
        [[0, 0], [0, 0], [0, 0], [0, 0]],
        [[0, 0], [1, 0], [1, float("nan")], [0, 1]],
    ],
)
def test_calculate_tilt_angle_rejects_invalid_polygon(polygon):
    with pytest.raises(ValueError):
        calculate_tilt_angle(polygon)


def test_threshold_equality_is_tilted():
    assert classify_tilt(15.0, 15.0) is True


def test_detection_serialization_uses_json_native_values():
    detection = TiltDetection(
        class_id=0,
        label="oxygen_cylinder",
        confidence=0.9,
        polygon=((0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0)),
        center=(0.5, 1.0),
        width=1.0,
        height=2.0,
        tilt_angle_degrees=0.0,
        is_tilted=False,
    )
    payload = detection.to_dict()
    assert payload["polygon"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [0.0, 2.0]]
    assert payload["center"] == [0.5, 1.0]
    assert payload["is_tilted"] is False


def test_detector_rejects_non_obb_model(tmp_path):
    config = make_config(tmp_path)
    with pytest.raises(ModelValidationError, match="OBB"):
        OBBTiltDetector(config, model_loader=lambda _: FakeModel(task="detect"))


@pytest.mark.parametrize(
    "names",
    [
        {0: "person"},
        {0: "oxygen_cylinder", 1: "oxygen_cylinder"},
        {"not-an-int": "oxygen_cylinder"},
    ],
)
def test_detector_rejects_invalid_target_names(tmp_path, names):
    config = make_config(tmp_path)
    with pytest.raises(ModelValidationError):
        OBBTiltDetector(config, model_loader=lambda _: FakeModel(names=names))


def test_detector_accepts_multiclass_model_and_selects_target(tmp_path):
    config = make_config(tmp_path)
    model = FakeModel(names={0: "person", 3: "oxygen_cylinder"}, obb=make_fake_obb((3,)))
    detector = OBBTiltDetector(config, model_loader=lambda _: model)
    detections = detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))
    assert detector.target_class_id == 3
    assert model.predict_kwargs["classes"] == [3]
    assert len(detections) == 1
    assert detections[0].label == "oxygen_cylinder"


def test_detector_filters_unexpected_returned_classes(tmp_path):
    config = make_config(tmp_path)
    model = FakeModel(names={0: "oxygen_cylinder", 1: "person"}, obb=make_fake_obb((1, 0)))
    detector = OBBTiltDetector(config, model_loader=lambda _: model)
    detections = detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))
    assert [item.class_id for item in detections] == [0]


def test_detector_rejects_non_obb_result(tmp_path):
    config = make_config(tmp_path)
    detector = OBBTiltDetector(config, model_loader=lambda _: FakeModel(obb=None))
    with pytest.raises(ModelValidationError, match="OBB result"):
        detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))


def test_annotation_does_not_mutate_source(tmp_path):
    config = make_config(tmp_path)
    model = FakeModel(obb=make_fake_obb())
    detector = OBBTiltDetector(config, model_loader=lambda _: model)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    original = frame.copy()
    annotated = detector.annotate(frame, detector.detect(frame))
    assert np.array_equal(frame, original)
    assert not np.array_equal(annotated, original)
