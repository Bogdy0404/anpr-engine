from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class PlateResult:
    text: str
    raw_text: str
    is_valid_ro: bool
    ocr_confidence: float
    detector_confidence: float
    bbox: BoundingBox
