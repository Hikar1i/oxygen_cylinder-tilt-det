"""Demonstration CLI for image and video OBB tilt inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence
from uuid import uuid4

import cv2

from obb_tilt_detector import (
    ConfigurationError,
    ModelValidationError,
    OBBTiltDetector,
    TiltDetection,
    load_config,
)


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".wmv"}


class InferenceApplicationError(RuntimeError):
    """Raised for invalid media or output operations in the demo CLI."""


def classify_source(source: str | Path) -> str:
    """Return `image` or `video` from a supported existing source path."""

    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise InferenceApplicationError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise InferenceApplicationError(f"Unsupported input file extension: {path.suffix or '<none>'}")


def _temporary_path(destination: Path) -> Path:
    return destination.with_name(
        f".{destination.stem}.{uuid4().hex}.tmp{destination.suffix}"
    )


def _write_json_atomic(destination: Path, payload: dict[str, Any]) -> None:
    temporary = _temporary_path(destination)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _serialize_detections(detections: Sequence[TiltDetection]) -> list[dict[str, Any]]:
    return [detection.to_dict() for detection in detections]


def _base_metadata(
    source: Path,
    output: Path,
    source_type: str,
    detector: OBBTiltDetector,
) -> dict[str, Any]:
    return {
        "source_type": source_type,
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "target_label": detector.config.target_label,
        "tilt_threshold_degrees": detector.config.tilt_threshold_degrees,
    }


def process_image(
    source: str | Path,
    output_directory: str | Path,
    detector: OBBTiltDetector,
) -> tuple[Path, Path]:
    """Infer one image and write annotated media and JSON results."""

    source_path = Path(source).expanduser().resolve()
    output_directory = Path(output_directory).expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if image is None:
        raise InferenceApplicationError(f"Unable to read image: {source_path}")

    detections = detector.detect(image)
    annotated = detector.annotate(image, detections)
    media_path = output_directory / f"{source_path.stem}_tilt{source_path.suffix.lower()}"
    json_path = output_directory / f"{source_path.stem}_tilt.json"
    temporary_media = _temporary_path(media_path)
    try:
        if not cv2.imwrite(str(temporary_media), annotated):
            raise InferenceApplicationError(f"Unable to write image: {media_path}")
        temporary_media.replace(media_path)
    finally:
        temporary_media.unlink(missing_ok=True)

    payload = _base_metadata(source_path, media_path, "image", detector)
    payload.update(
        {
            "image": {"width": int(image.shape[1]), "height": int(image.shape[0])},
            "detections": _serialize_detections(detections),
        }
    )
    _write_json_atomic(json_path, payload)
    return media_path, json_path


def process_video(
    source: str | Path,
    output_directory: str | Path,
    detector: OBBTiltDetector,
) -> tuple[Path, Path]:
    """Infer a video frame-by-frame and stream annotated media and JSON results."""

    source_path = Path(source).expanduser().resolve()
    output_directory = Path(output_directory).expanduser().resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    media_path = output_directory / f"{source_path.stem}_tilt.mp4"
    json_path = output_directory / f"{source_path.stem}_tilt.json"
    temporary_media = _temporary_path(media_path)
    temporary_json = _temporary_path(json_path)

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise InferenceApplicationError(f"Unable to open video: {source_path}")
    writer = None
    completed = False
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0.0 or width <= 0 or height <= 0:
            raise InferenceApplicationError(
                f"Video has invalid metadata: fps={fps}, width={width}, height={height}"
            )
        writer = cv2.VideoWriter(
            str(temporary_media),
            cv2.VideoWriter_fourcc(*detector.config.video_codec),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise InferenceApplicationError(
                f"Unable to create video with codec {detector.config.video_codec!r}: {media_path}"
            )

        header = _base_metadata(source_path, media_path, "video", detector)
        header["video"] = {"width": width, "height": height, "fps": fps}
        with temporary_json.open("w", encoding="utf-8") as json_file:
            serialized_header = json.dumps(header, ensure_ascii=False)
            json_file.write(serialized_header[:-1])
            json_file.write(', "frames": [')
            frame_index = 0
            first_frame = True
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                detections = detector.detect(frame)
                writer.write(detector.annotate(frame, detections))
                frame_payload = {
                    "frame_index": frame_index,
                    "timestamp_ms": frame_index / fps * 1000.0,
                    "detections": _serialize_detections(detections),
                }
                if not first_frame:
                    json_file.write(",")
                json_file.write(json.dumps(frame_payload, ensure_ascii=False))
                first_frame = False
                frame_index += 1
            json_file.write("]}\n")
        if frame_index == 0:
            raise InferenceApplicationError(f"Video contains no readable frames: {source_path}")
        completed = True
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not completed:
            temporary_media.unlink(missing_ok=True)
            temporary_json.unlink(missing_ok=True)

    temporary_media.replace(media_path)
    temporary_json.replace(json_path)
    return media_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect configured OBB targets and classify their long-axis tilt."
    )
    parser.add_argument("--source", required=True, help="Input image or video path")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).with_name("config.yaml")),
        help="YAML configuration path (default: config.yaml beside this script)",
    )
    parser.add_argument(
        "--output-dir",
        help="Override the output directory configured in YAML",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        source_path = Path(args.source).expanduser().resolve()
        source_type = classify_source(source_path)
        config = load_config(args.config)
        detector = OBBTiltDetector(config)
        output_directory = (
            Path(args.output_dir).expanduser().resolve()
            if args.output_dir
            else config.output_directory
        )
        if source_type == "image":
            media_path, json_path = process_image(source_path, output_directory, detector)
        else:
            media_path, json_path = process_video(source_path, output_directory, detector)
    except (ConfigurationError, ModelValidationError, InferenceApplicationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"Annotated output: {media_path}")
    print(f"JSON output: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
