from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from infer import (
    InferenceApplicationError,
    classify_source,
    main,
    process_image,
    process_video,
)


class FakeDetector:
    def __init__(self, output_directory: Path):
        self.config = SimpleNamespace(
            output_directory=output_directory,
            target_label="oxygen_cylinder",
            tilt_threshold_degrees=15.0,
            video_codec="mp4v",
        )
        self.seen_frames = 0

    def detect(self, frame):
        self.seen_frames += 1
        return []

    def annotate(self, frame, detections):
        annotated = frame.copy()
        annotated[0, 0] = (255, 255, 255)
        return annotated


@pytest.mark.parametrize("suffix", [".jpg", ".JPEG", ".png", ".webp"])
def test_classify_source_recognizes_images(tmp_path, suffix):
    path = tmp_path / f"input{suffix}"
    path.touch()
    assert classify_source(path) == "image"


@pytest.mark.parametrize("suffix", [".mp4", ".AVI", ".mov", ".mkv"])
def test_classify_source_recognizes_videos(tmp_path, suffix):
    path = tmp_path / f"input{suffix}"
    path.touch()
    assert classify_source(path) == "video"


def test_classify_source_rejects_missing_and_unsupported_inputs(tmp_path):
    with pytest.raises(InferenceApplicationError, match="not found"):
        classify_source(tmp_path / "missing.jpg")
    path = tmp_path / "input.txt"
    path.touch()
    with pytest.raises(InferenceApplicationError, match="Unsupported"):
        classify_source(path)


def test_process_image_writes_annotated_media_and_json(tmp_path):
    source = tmp_path / "input.jpg"
    cv2.imwrite(str(source), np.zeros((32, 48, 3), dtype=np.uint8))
    detector = FakeDetector(tmp_path / "configured-output")
    media_path, json_path = process_image(source, tmp_path / "out", detector)
    assert media_path.name == "input_tilt.jpg"
    assert media_path.is_file()
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["source_type"] == "image"
    assert payload["image"] == {"width": 48, "height": 32}
    assert payload["detections"] == []


def test_process_image_rejects_unreadable_image(tmp_path):
    source = tmp_path / "broken.jpg"
    source.touch()
    with pytest.raises(InferenceApplicationError, match="Unable to read image"):
        process_image(source, tmp_path / "out", FakeDetector(tmp_path / "out"))


def test_process_video_writes_each_frame_and_json(tmp_path):
    source = tmp_path / "input.avi"
    writer = cv2.VideoWriter(
        str(source),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (32, 24),
    )
    assert writer.isOpened()
    for value in (0, 40, 80):
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()

    detector = FakeDetector(tmp_path / "configured-output")
    media_path, json_path = process_video(source, tmp_path / "out", detector)
    assert media_path.name == "input_tilt.mp4"
    assert media_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["source_type"] == "video"
    assert payload["video"]["fps"] == pytest.approx(5.0)
    assert [frame["frame_index"] for frame in payload["frames"]] == [0, 1, 2]
    assert payload["frames"][2]["timestamp_ms"] == pytest.approx(400.0)
    assert detector.seen_frames == 3


def test_main_returns_nonzero_for_missing_source(tmp_path, capsys):
    status = main(["--source", str(tmp_path / "missing.jpg")])
    assert status == 2
    assert "not found" in capsys.readouterr().err
