from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from anpr_engine.pipeline import ANPRPipeline, draw_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ANPR Engine - Recunoaștere numere de înmatriculare"
    )
    parser.add_argument("image", type=Path, help="Calea către imaginea de analizat")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/result.jpg"),
        help="Unde se salvează imaginea procesată (implicit: outputs/result.jpg)",
    )
    args = parser.parse_args()

    pipeline = ANPRPipeline()
    frame, results = pipeline.predict_file(args.image)

    if not results:
        print("Nu a fost detectat niciun număr de înmatriculare.")
        return

    for idx, res in enumerate(results, start=1):
        status = "RO" if res.is_valid_ro else "ALT"
        extra = f" (brut: {res.raw_text})" if res.raw_text != res.text else ""
        print(
            f"[{idx}] [{status}] Număr: {res.text}{extra} | "
            f"OCR: {res.ocr_confidence:.1%} | Detecție: {res.detector_confidence:.1%}"
        )

    annotated = draw_results(frame, results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), annotated)
    print(f"Imaginea procesată a fost salvată în: {args.output}")
