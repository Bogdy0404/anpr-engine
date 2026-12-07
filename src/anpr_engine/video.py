from __future__ import annotations

import time
from pathlib import Path

import cv2

from anpr_engine.pipeline import ANPRPipeline, draw_results
from anpr_engine.schemas import PlateResult


def process_video(
    source: str | Path,
    pipeline: ANPRPipeline,
    output_path: Path | None = None,
    *,
    frame_skip: int = 2,
    show: bool = False,
) -> dict[str, PlateResult]:
    """Procesează un fișier video sau un stream webcam (ex. '0')."""
    capture_source: int | str = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        raise RuntimeError(f"Nu am putut deschide sursa video: {source}")

    writer: cv2.VideoWriter | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    best_seen: dict[str, PlateResult] = {}
    last_results: list[PlateResult] = []
    frame_idx = 0
    step = max(1, frame_skip)
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                last_results = pipeline.predict_frame(frame)
                for res in last_results:
                    prev = best_seen.get(res.text)
                    if prev is None or res.ocr_confidence > prev.ocr_confidence:
                        best_seen[res.text] = res

            annotated = draw_results(frame, last_results)
            now = time.perf_counter()
            fps_val = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                annotated,
                f"FPS: {fps_val:.1f}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(annotated)

            if show:
                cv2.imshow("ANPR Engine (apasa Q pentru iesire)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    return best_seen
