from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from fast_alpr import ALPR

from anpr_engine.postprocess import parse_romanian_plate
from anpr_engine.schemas import BoundingBox, PlateResult


class ANPRPipeline:
    """Detectează și citește numerele de înmatriculare dintr-o imagine."""

    def __init__(
        self,
        min_confidence: float = 0.4,
        min_ocr_confidence: float = 0.5,
        min_text_length: int = 4,
        providers: list[str] | None = None,
    ) -> None:
        self.min_confidence = min_confidence
        self.min_ocr_confidence = min_ocr_confidence
        self.min_text_length = min_text_length

        # Pe macOS, CoreML EP aruncă erori pe tensori goi (frame-uri fără plăcuțe)
        if providers is None and sys.platform == "darwin":
            providers = ["CPUExecutionProvider"]

        self._alpr = ALPR(
            detector_conf_thresh=min_confidence,
            detector_providers=providers,
            ocr_providers=providers,
        )

    def predict_frame(self, frame: np.ndarray) -> list[PlateResult]:
        raw_results = self._alpr.predict(frame)
        plates: list[PlateResult] = []

        for item in raw_results:
            det_conf = float(item.detection.confidence)
            if det_conf < self.min_confidence or item.ocr is None:
                continue

            raw_ocr_conf = item.ocr.confidence
            if isinstance(raw_ocr_conf, (int, float)):
                ocr_conf = float(raw_ocr_conf)
            elif len(raw_ocr_conf) > 0:
                ocr_conf = float(np.mean(raw_ocr_conf))
            else:
                ocr_conf = 0.0

            raw_text = item.ocr.text.strip()
            clean_text, is_valid_ro = parse_romanian_plate(raw_text)
            if (
                len(clean_text) < self.min_text_length
                or ocr_conf < self.min_ocr_confidence
            ):
                continue

            box = item.detection.bounding_box
            plates.append(
                PlateResult(
                    text=clean_text,
                    raw_text=raw_text,
                    is_valid_ro=is_valid_ro,
                    ocr_confidence=round(ocr_conf, 3),
                    detector_confidence=round(det_conf, 3),
                    bbox=BoundingBox(
                        x1=int(box.x1),
                        y1=int(box.y1),
                        x2=int(box.x2),
                        y2=int(box.y2),
                    ),
                )
            )

        return plates

    def predict_file(
        self, image_path: str | Path
    ) -> tuple[np.ndarray, list[PlateResult]]:
        path = Path(image_path)
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(f"Nu am putut citi imaginea: {path}")

        results = self.predict_frame(frame)
        return frame, results


def draw_results(frame: np.ndarray, results: list[PlateResult]) -> np.ndarray:
    """Desenează chenarele și textul detectat pe o copie a imaginii."""
    annotated = frame.copy()

    for res in results:
        x1, y1, x2, y2 = res.bbox.x1, res.bbox.y1, res.bbox.x2, res.bbox.y2
        color = (0, 220, 0) if res.is_valid_ro else (0, 180, 255)
        label = f"{res.text} ({res.ocr_confidence:.0%})"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text_y = max(y1 - 10, 25)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated
