# ANPR Engine

[![CI](https://github.com/Bogdy0404/anpr-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Bogdy0404/anpr-engine/actions/workflows/ci.yml)

Fast, lightweight Automatic Number Plate Recognition (ANPR) tool built in Python with ONNX Runtime, OpenCV, and position-aware post-processing for Romanian license plates.

## Features

- **Fast ONNX Inference:** Plate detection and dedicated OCR via `fast-alpr` and `onnxruntime` (no heavy PyTorch runtime required).
- **Romanian Plate Post-Processing:** Normalizes text, fixes common OCR confusions (`0/O`, `1/I`, `8/B`, `5/S`) by character position, and validates standard and temporary (red) Romanian formats while preserving foreign plates.
- **Image, Video & Webcam CLI:** Single installable command (`anpr-engine`) supporting images, video files with configurable frame skipping, and live webcam feeds.
- **Clean Engineering Setup:** `src/` layout managed with `uv`, automated linting (`ruff`), unit tests (`pytest`), and GitHub Actions CI.

## Project Structure

```text
anpr-engine/
├── .github/workflows/ci.yml
├── src/anpr_engine/
│   ├── cli.py          # CLI entry point (image & video subcommands)
│   ├── pipeline.py     # Detection, OCR, and annotation logic
│   ├── postprocess.py  # Romanian plate correction & validation
│   ├── schemas.py      # Typed immutable result dataclasses
│   └── video.py        # Video & webcam processing loop
├── tests/
│   └── test_postprocess.py
└── pyproject.toml
```

## Quickstart

Requires Python 3.10–3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone [https://github.com/](https://github.com/)Bogdy0404/anpr-engine.git
cd anpr-engine
uv sync
```

### Run on an image

```bash
uv run anpr-engine image path/to/car.jpg -o outputs/result.jpg
```

### Run on a video or webcam

```bash
# Video file (runs inference every 2 frames)
uv run anpr-engine video path/to/traffic.mp4 -o outputs/result.mp4 --frame-skip 2

# Live webcam preview (press Q to quit)
uv run anpr-engine video 0 --show
```

## Development

```bash
uv run ruff check src tests
uv run pytest
```

## License

MIT
