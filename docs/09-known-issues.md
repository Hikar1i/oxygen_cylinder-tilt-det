# Known Issues and Limitations

- Tilt is the OBB long-axis angle in the image plane. It is not a perspective-corrected physical-world angle.
- The algorithm assumes the object's meaningful orientation follows its longest OBB edge. Approximately square targets have no stable long axis and are unsuitable.
- Video frames are classified independently. There is no tracking, temporal smoothing, or debounce behavior, so detections near the threshold may change state between frames.
- The default threshold of `15°` is an initial operational value, not a value calibrated against a labeled tilt dataset.
- Video output depends on OpenCV support for the configured four-character codec. The default is `mp4v`; availability varies by OpenCV/FFmpeg build.
- The first implementation supports Ultralytics `.pt` weights. The supplied ONNX export is not used by the inference core.
