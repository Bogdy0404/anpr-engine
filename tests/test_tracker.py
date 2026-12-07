from anpr_engine.schemas import BoundingBox, PlateResult
from anpr_engine.tracker import PlateTracker, compute_iou

DEFAULT_BOX = BoundingBox(100, 100, 260, 150)


def _make_plate(
    text: str,
    *,
    is_valid_ro: bool = True,
    ocr_conf: float = 0.95,
    box: BoundingBox = DEFAULT_BOX,
) -> PlateResult:
    return PlateResult(
        text=text,
        raw_text=text.replace(" ", ""),
        is_valid_ro=is_valid_ro,
        ocr_confidence=ocr_conf,
        detector_confidence=0.9,
        bbox=box,
    )


def test_compute_iou() -> None:
    a = BoundingBox(0, 0, 100, 100)
    b = BoundingBox(0, 0, 100, 100)
    c = BoundingBox(200, 200, 300, 300)
    assert compute_iou(a, b) == 1.0
    assert compute_iou(a, c) == 0.0


def test_tracker_votes_for_most_stable_reading() -> None:
    tracker = PlateTracker(min_hits=3)
    tracker.update([_make_plate("VN 43 JAR", ocr_conf=0.90)], frame_idx=0)
    tracker.update([_make_plate("VN 43 JAN", ocr_conf=0.98)], frame_idx=2)
    tracker.update([_make_plate("VN 43 JAN", ocr_conf=0.99)], frame_idx=4)
    out = tracker.update([_make_plate("VN 43 JAN", ocr_conf=1.0)], frame_idx=6)

    assert len(out) == 1
    assert out[0].text == "VN 43 JAN"

    confirmed = tracker.get_confirmed_plates()
    assert len(confirmed) == 1
    assert confirmed[0].plate.text == "VN 43 JAN"
    assert confirmed[0].hits == 4


def test_tracker_filters_short_glitches_and_keeps_finished_tracks() -> None:
    tracker = PlateTracker(max_age=4, min_hits=3)
    car_box = BoundingBox(10, 10, 150, 60)
    glitch_box = BoundingBox(400, 400, 500, 440)

    tracker.update([_make_plate("B 122 FPV", box=car_box)], frame_idx=0)
    tracker.update(
        [
            _make_plate("B 122 FPV", box=car_box),
            _make_plate("B366", is_valid_ro=False, box=glitch_box),
        ],
        frame_idx=2,
    )
    tracker.update([_make_plate("B 122 FPV", box=car_box)], frame_idx=4)
    # Trec cadre goale până expiră track-ul mașinii
    tracker.update([], frame_idx=20)

    confirmed = tracker.get_confirmed_plates()
    assert len(confirmed) == 1
    assert confirmed[0].plate.text == "B 122 FPV"
    assert confirmed[0].hits == 3
