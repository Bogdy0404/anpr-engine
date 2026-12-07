from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fast_alpr import ALPR

from anpr_engine.schemas import BoundingBox, PlateResult


class ANPRPipeline:
    """Detectează și citește numerele de înmatriculare dintr-o imagine."""

    def __init__(self, min_confidence: float = 0.4) -> None:
        self.min_confidence = min_confidence
        # Modelele ONNX se descarcă automat la prima rulare și rămân în cache local
        self._alpr = ALPR()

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

            box = item.detection.bounding_box
            plates.append(
                PlateResult(
                    text=item.ocr.text.strip(),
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

    def predict_file(self, image_path: str | Path) -> tuple[np.ndarray, list[PlateResult]]:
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
        label = f"{res.text} ({res.ocr_confidence:.0%})"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        text_y = max(y1 - 10, 25)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated
