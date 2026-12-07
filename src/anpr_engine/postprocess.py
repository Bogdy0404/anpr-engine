from __future__ import annotations

import re

RO_COUNTIES: frozenset[str] = frozenset(
    {
        "AB", "AG", "AR", "BC", "BH", "BN", "BR", "BT", "BV", "BZ",
        "CJ", "CL", "CS", "CT", "CV", "DB", "DJ", "GJ", "GL", "GR",
        "HD", "HR", "IF", "IL", "IS", "MH", "MM", "MS", "NT", "OT",
        "PH", "SB", "SJ", "SM", "SV", "TL", "TM", "TR", "VL", "VN",
        "VS",
    }
)

DIGIT_TO_LETTER: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

LETTER_TO_DIGIT: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}


def normalize_text(text: str) -> str:
    """Elimină spațiile și simbolurile, păstrând doar litere mari și cifre."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _fix_segment(segment: str, *, expect_letters: bool) -> str:
    table = DIGIT_TO_LETTER if expect_letters else LETTER_TO_DIGIT
    return "".join(table.get(ch, ch) for ch in segment)


def parse_romanian_plate(raw_text: str) -> tuple[str, bool]:
    """Curăță și validează un număr de înmatriculare românesc.

    Returnează tuplul (text_formatat, este_valid_ro).
    Dacă nu se potrivește cu formatele din România, returnează textul normalizat
    fără să îl modifice agresiv.
    """
    raw = normalize_text(raw_text)
    if not raw:
        return "", False

    # 1. Numere roșii (provizorii) județ: ex. CJ 012345 (8 caractere)
    if len(raw) == 8:
        county = _fix_segment(raw[:2], expect_letters=True)
        digits = _fix_segment(raw[2:], expect_letters=False)
        if county in RO_COUNTIES and digits.isdigit():
            return f"{county} {digits}", True

    # 2. Numere roșii (provizorii) București: ex. B 123456 (7 caractere)
    if len(raw) == 7 and sum(ch.isdigit() for ch in raw[4:]) >= 2:
        prefix = _fix_segment(raw[0], expect_letters=True)
        digits = _fix_segment(raw[1:], expect_letters=False)
        if prefix == "B" and digits.isdigit():
            return f"B {digits}", True

    # 3. Număr standard județ: ex. CJ 01 ABC (7 caractere)
    if len(raw) == 7 and raw[1].isalpha():
        county = _fix_segment(raw[:2], expect_letters=True)
        digits = _fix_segment(raw[2:4], expect_letters=False)
        letters = _fix_segment(raw[4:], expect_letters=True)
        if county in RO_COUNTIES and digits.isdigit() and letters.isalpha():
            return f"{county} {digits} {letters}", True

    # 4. Număr standard București: ex. B 12 ABC (6) sau B 123 ABC (7)
    if len(raw) in (6, 7):
        prefix = _fix_segment(raw[0], expect_letters=True)
        digits = _fix_segment(raw[1:-3], expect_letters=False)
        letters = _fix_segment(raw[-3:], expect_letters=True)
        if prefix == "B" and digits.isdigit() and letters.isalpha():
            return f"B {digits} {letters}", True

    return raw, False
