# Project Background and Business Goals

## Current Facts

- The project detects one configured target class with an Ultralytics OBB model.
- Each detected oriented box is classified by its unsigned long-axis deviation from image vertical.
- The supplied default model targets `oxygen_cylinder`; the reusable algorithm does not hard-code that label.
- The demonstration entry point supports individual image and video files and produces annotated media plus JSON.

## Success Criteria

- Reject a loaded model unless its task is `obb` and its labels contain the configured target exactly once.
- Return only the configured target from single- or multi-class models.
- Report direction-independent angles from `0°` (vertical) through `90°` (horizontal).
- Treat an angle equal to the configured threshold as tilted.
- Keep model, inference, threshold, and output tuning outside Python source code.
