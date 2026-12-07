# ANPR Engine

[![CI](https://github.com/Bogdy0404/anpr-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Bogdy0404/anpr-engine/actions/workflows/ci.yml)

Fast, lightweight Automatic Number Plate Recognition (ANPR) engine built in Python with ONNX Runtime, OpenCV, position-aware Romanian plate post-processing, and IoU-based temporal voting for video streams.

## Features

- **Fast ONNX Inference:** Plate detection and dedicated OCR via `fast-alpr` and `onnxruntime` (no heavy PyTorch runtime required, with automatic `CPUExecutionProvider` fallback on macOS).
- **Romanian Plate Post-Processing:** Normalizes text, fixes common OCR confusions (`0/O`, `1/I`, `8/B`, `5/S`) by character position, and validates standard and temporary (red) Romanian formats while preserving foreign plates.
- **Temporal Voting Tracker:** Tracks detected plates across frames using Bounding Box IoU and aggregates confidence-weighted votes to eliminate single-frame OCR glitches.
- **Image, Video & Webcam CLI:** Single installable command (`anpr-engine`) supporting images, video files with configurable `--frame-skip` and `--min-hits`, and live webcam feeds.
- **Clean Engineering Setup:** `src/` layout managed with `uv`, automated linting (`ruff`), unit tests (`pytest`), and GitHub Actions CI.

## Project Structure

```text
anpr-engine/
├── .github/workflows/ci.yml
├── src/anpr_engine/
│   ├── cli.py          # CLI entry point (image & video subcommands)
│   ├── pipeline.py     # Detection, OCR, filtering, and annotation
│   ├── postprocess.py  # Romanian plate correction & validation
│   ├── schemas.py      # Typed immutable result dataclasses
│   ├── tracker.py      # IoU tracking & temporal voting for video
│   └── video.py        # Video & webcam processing loop
├── tests/
│   ├── test_postprocess.py
│   └── test_tracker.py
└── pyproject.toml
```

## Quickstart

Requires Python 3.10–3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone [https://github.com/Bogdy0404/anpr-engine.git](https://github.com/Bogdy0404/anpr-engine.git)
cd anpr-engine
uv sync
```

### Run on an image

```bash
uv run anpr-engine image path/to/car.jpg -o outputs/result.jpg
```

### Run on a video or webcam

```bash
# Video file (runs inference every 2 frames, confirms after 3 hits)
uv run anpr-engine video path/to/traffic.mp4 -o outputs/result.mp4 --frame-skip 2 --min-hits 3

# Live webcam preview (press Q to quit)
uv run anpr-engine video 0 --show
```

## Example Output

```text
$ uv run anpr-engine image car.jpg
[1] [RO] Număr: B 123 ABC (brut: B123ABC) | OCR: 99.4% | Detecție: 88.2%
Imaginea procesată a fost salvată în: outputs/result.jpg

$ uv run anpr-engine video traffic.mp4 --frame-skip 2 --min-hits 3
Numere confirmate:
  [RO] B 123 ABC (OCR maxim: 100.0%, confirmat în 14 frame-uri)
  [RO] CJ 01 XYZ (OCR maxim: 98.7%, confirmat în 9 frame-uri)
```

## Development

```bash
uv run ruff check src tests
uv run pytest
```

## License

MIT
