from __future__ import annotations

from dataclasses import dataclass, field

from anpr_engine.schemas import BoundingBox, PlateResult


@dataclass(frozen=True)
class ConfirmedPlate:
    plate: PlateResult
    hits: int


@dataclass
class _PlateTrack:
    track_id: int
    bbox: BoundingBox
    last_seen_frame: int
    hits: int = 0
    votes: dict[str, float] = field(default_factory=dict)
    best_by_text: dict[str, PlateResult] = field(default_factory=dict)

    def add_reading(self, result: PlateResult, frame_idx: int) -> None:
        self.bbox = result.bbox
        self.last_seen_frame = frame_idx
        self.hits += 1

        bonus = 1.5 if result.is_valid_ro else 1.0
        score = result.ocr_confidence * bonus
        self.votes[result.text] = self.votes.get(result.text, 0.0) + score

        prev = self.best_by_text.get(result.text)
        if prev is None or result.ocr_confidence > prev.ocr_confidence:
            self.best_by_text[result.text] = result

    def winning_plate(self) -> PlateResult:
        best_text = max(self.votes, key=lambda t: self.votes[t])
        best = self.best_by_text[best_text]
        return PlateResult(
            text=best.text,
            raw_text=best.raw_text,
            is_valid_ro=best.is_valid_ro,
            ocr_confidence=best.ocr_confidence,
            detector_confidence=best.detector_confidence,
            bbox=self.bbox,
        )


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Calculează Intersection over Union (IoU) între două chenare."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
    area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


class PlateTracker:
    """Stabilizează citirile OCR pe video prin asociere IoU și votare temporală."""

    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_age: int = 15,
        min_hits: int = 3,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self._active: list[_PlateTrack] = []
        self._finished: list[_PlateTrack] = []

    def update(
        self, results: list[PlateResult], frame_idx: int
    ) -> list[PlateResult]:
        matched_ids: set[int] = set()
        frame_output: list[PlateResult] = []

        for res in results:
            best_track: _PlateTrack | None = None
            best_iou = self.iou_threshold

            for track in self._active:
                if track.track_id in matched_ids:
                    continue
                iou = compute_iou(track.bbox, res.bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_track = track

            if best_track is None:
                best_track = _PlateTrack(
                    track_id=self._next_id,
                    bbox=res.bbox,
                    last_seen_frame=frame_idx,
                )
                self._next_id += 1
                self._active.append(best_track)

            best_track.add_reading(res, frame_idx)
            matched_ids.add(best_track.track_id)
            frame_output.append(best_track.winning_plate())

        still_active: list[_PlateTrack] = []
        for track in self._active:
            if frame_idx - track.last_seen_frame > self.max_age:
                self._finished.append(track)
            else:
                still_active.append(track)
        self._active = still_active

        return frame_output

    def get_confirmed_plates(self) -> list[ConfirmedPlate]:
        """Returnează numerele confirmate, deduplicate și sortate după stabilitate."""
        aggregated: dict[str, tuple[PlateResult, int]] = {}

        for track in [*self._active, *self._finished]:
            if track.hits < self.min_hits:
                continue

            winner = track.winning_plate()
            prev = aggregated.get(winner.text)
            if prev is None:
                aggregated[winner.text] = (winner, track.hits)
            else:
                prev_plate, prev_hits = prev
                best_plate = (
                    winner
                    if winner.ocr_confidence > prev_plate.ocr_confidence
                    else prev_plate
                )
                aggregated[winner.text] = (best_plate, prev_hits + track.hits)

        confirmed = [
            ConfirmedPlate(plate=plate, hits=hits)
            for plate, hits in aggregated.values()
        ]
        confirmed.sort(
            key=lambda item: (item.hits, item.plate.ocr_confidence),
            reverse=True,
        )
        return confirmed
