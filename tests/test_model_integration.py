from pathlib import Path

import pytest

from obb_tilt_detector import ConfigurationError, OBBTiltDetector, load_config


@pytest.mark.integration
def test_supplied_model_is_obb_with_configured_target():
    config_path = Path(__file__).parents[1] / "config.yaml"
    try:
        config = load_config(config_path)
    except ConfigurationError as exc:
        if "Model file not found" in str(exc):
            pytest.skip(str(exc))
        raise

    detector = OBBTiltDetector(config)

    assert detector.model.task == "obb"
    assert detector.target_class_id == 0
    assert detector.names == {0: "oxygen_cylinder"}
