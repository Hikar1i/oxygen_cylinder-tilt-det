# Multi-Environment Startup

## Local Development

The verified local environment is Conda `cu12-dev`, currently using Python 3.12 with a CUDA-enabled PyTorch stack. Conda owns Python, CUDA, and PyTorch; uv owns the project dependency declaration and lock.

```bash
conda activate cu12-dev
uv lock --check
uv pip install --python "$CONDA_PREFIX/bin/python" -r pyproject.toml --group dev
python -m pytest -m "not integration" -v
```

The explicit `--python` target installs only into `cu12-dev` and does not create `.venv`. Ordinary `uv sync` and `uv run` are not the documented workflow because they default to the project's virtual environment. The lock constrains PyTorch to the verified 2.9 line and torchvision to the 0.24 line.

## Inference

```bash
conda activate cu12-dev
python infer.py --source path/to/image.jpg
python infer.py --source path/to/video.mp4
```

The default configuration expects the supplied model at the relative path recorded in `config.yaml`. Relative model and output paths resolve from the selected configuration file, not the process working directory.

## Staging and Production

Unknown. No service wrapper, container, deployment target, or release process is currently defined.
