# Multi-Environment Startup

## Local Development

Supported source syntax requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -m "not integration" -v
```

For a CPU-only Linux environment, install `torch` and `torchvision` from `https://download.pytorch.org/whl/cpu` before installing project requirements. CUDA deployments should install the PyTorch build matching the host driver and then set `inference.device` as accepted by Ultralytics.

## Inference

```bash
python infer.py --source path/to/image.jpg
python infer.py --source path/to/video.mp4
```

The default configuration expects the supplied model at the relative path recorded in `config.yaml`. Relative model and output paths resolve from the selected configuration file, not the process working directory.

## Staging and Production

Unknown. No service wrapper, container, deployment target, or release process is currently defined.
