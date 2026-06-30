# OBB 目标倾斜检测

基于 Ultralytics OBB 模型检测指定类别，并按旋转框长轴相对图像竖直方向的夹角判断目标是否倾斜。核心模块可复用于其他 OBB 模型；默认配置使用仓库 `models/` 下的氧气瓶模型。

## 环境准备

项目使用 Conda 环境 `cu12-dev` 提供 Python、CUDA 和 PyTorch，使用 uv 管理项目依赖声明与锁文件：

```bash
conda activate cu12-dev
uv lock --check
uv pip install --python "$CONDA_PREFIX/bin/python" -r pyproject.toml --group dev
```

`pyproject.toml` 声明依赖，`uv.lock` 保存解析结果。安装命令显式指定 Conda 解释器，因此不会创建第二个 `.venv`。不要在本项目中使用普通 `uv sync` 或 `uv run`，它们默认选择或创建项目 `.venv`。

## 演示推理

图片和视频使用同一个入口，脚本根据后缀自动识别输入类型：

```bash
python infer.py --source path/to/image.jpg
python infer.py --source path/to/video.mp4
python infer.py --source path/to/image.jpg --config config.yaml --output-dir outputs
```

图片生成 `<名称>_tilt.<原扩展名>` 和 `<名称>_tilt.json`；视频生成 `<名称>_tilt.mp4` 和 `<名称>_tilt.json`。旋转框为绿色时目标未倾斜，为红色时目标倾斜。

## 配置

运行参数集中在 [config.yaml](config.yaml)：

- `model.path`：Ultralytics `.pt` 权重；
- `model.target_label`：需要检测和判断倾斜的类别，必须存在于模型标签中；
- `inference.confidence`、`iou_threshold`、`image_size`、`device`：推理参数；
- `tilt.threshold_degrees`：可调整的倾斜阈值；
- `output.directory`、`video_codec`、`draw_labels`：输出参数。

相对路径以配置文件所在目录为基准。模型必须满足 `task == "obb"`；允许多类别模型，但仅输出配置类别。

## Python API

```python
import cv2

from obb_tilt_detector import OBBTiltDetector

detector = OBBTiltDetector.from_config("config.yaml")
frame = cv2.imread("path/to/image.jpg")
detections = detector.detect(frame)

for detection in detections:
    print(detection.tilt_angle_degrees, detection.is_tilted)
```

角度范围为 `0°–90°`，不区分左右方向；达到或超过阈值即判为倾斜。

## 测试

```bash
conda activate cu12-dev
uv pip install --python "$CONDA_PREFIX/bin/python" -r pyproject.toml --group dev
python -m pytest -m "not integration" -v
python -m pytest -m integration -v
```

集成测试会加载 `config.yaml` 指向的真实权重。更多信息见 [测试策略](docs/06-testing-strategy.md)。

## 项目文档

- [项目背景](docs/01-project-background.md)
- [架构](docs/02-architecture.md)
- [API](docs/04-api.md)
- [测试策略](docs/06-testing-strategy.md)
- [环境启动](docs/08-environments.md)
- [已知问题](docs/09-known-issues.md)
