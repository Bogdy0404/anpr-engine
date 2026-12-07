import pytest

from anpr_engine.postprocess import parse_romanian_plate


@pytest.mark.parametrize(
    ("raw_input", "expected_text", "expected_valid"),
    [
        ("B123ABC", "B 123 ABC", True),
        ("b-12-xyz", "B 12 XYZ", True),
        ("8012A8C", "B 012 ABC", True),
        ("BO55XYZ", "B 055 XYZ", True),
        ("CJ01ABC", "CJ 01 ABC", True),
        ("CJO1A8C", "CJ 01 ABC", True),
        ("1F 99 D0G", "IF 99 DOG", True),
        ("8Z12ABC", "BZ 12 ABC", True),
        ("B123456", "B 123456", True),
        ("CJ012345", "CJ 012345", True),
        ("DE1234", "DE1234", False),
        ("", "", False),
    ],
)
def test_parse_romanian_plate(
    raw_input: str, expected_text: str, expected_valid: bool
) -> None:
    text, is_valid = parse_romanian_plate(raw_input)
    assert text == expected_text
    assert is_valid is expected_valid
