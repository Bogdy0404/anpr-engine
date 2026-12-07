from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from anpr_engine.pipeline import ANPRPipeline, draw_results
from anpr_engine.video import process_video


def _run_image(args: argparse.Namespace) -> None:
    pipeline = ANPRPipeline(min_confidence=args.min_conf)
    frame, results = pipeline.predict_file(args.source)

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


def _run_video(args: argparse.Namespace) -> None:
    pipeline = ANPRPipeline(min_confidence=args.min_conf)
    confirmed = process_video(
        source=args.source,
        pipeline=pipeline,
        output_path=args.output,
        frame_skip=args.frame_skip,
        min_hits=args.min_hits,
        show=args.show,
    )

    if not confirmed:
        print("Nu a fost confirmat niciun număr în video.")
        return

    print("\nNumere confirmate:")
    for item in confirmed:
        res = item.plate
        status = "RO" if res.is_valid_ro else "ALT"
        print(
            f"  [{status}] {res.text} "
            f"(OCR maxim: {res.ocr_confidence:.1%}, confirmat în {item.hits} frame-uri)"
        )

    if args.output is not None:
        print(f"\nVideo-ul procesat a fost salvat în: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ANPR Engine - Recunoaștere numere de înmatriculare"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    img_parser = subparsers.add_parser("image", help="Analizează o imagine")
    img_parser.add_argument("source", type=Path, help="Calea către imagine")
    img_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/result.jpg"),
        help="Unde se salvează imaginea (implicit: outputs/result.jpg)",
    )
    img_parser.add_argument(
        "--min-conf",
        type=float,
        default=0.4,
        help="Pragul minim de încredere pentru detecție (implicit: 0.4)",
    )
    img_parser.set_defaults(func=_run_image)

    vid_parser = subparsers.add_parser(
        "video", help="Analizează un fișier video sau webcam (ex. 0)"
    )
    vid_parser.add_argument(
        "source", type=str, help="Calea către video sau index webcam (0)"
    )
    vid_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Salvează video-ul adnotat (ex. outputs/result.mp4)",
    )
    vid_parser.add_argument(
        "--frame-skip",
        type=int,
        default=2,
        help="Rulează inferența o dată la N frame-uri (implicit: 2)",
    )
    vid_parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Număr minim de frame-uri pentru confirmarea plăcuței (implicit: 3)",
    )
    vid_parser.add_argument(
        "--show",
        action="store_true",
        help="Afișează preview live în fereastră (apasă Q pentru ieșire)",
    )
    vid_parser.add_argument(
        "--min-conf",
        type=float,
        default=0.4,
        help="Pragul minim de încredere pentru detecție (implicit: 0.4)",
    )
    vid_parser.set_defaults(func=_run_video)

    args = parser.parse_args()
    args.func(args)
