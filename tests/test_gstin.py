import pytest

from kirana.domain.gstin import STATE_CODES, is_valid_gstin, make_gstin, state_of


def test_known_gstin_and_state() -> None:
    assert is_valid_gstin("27AAPFU0939F1ZV")
    assert state_of("27AAPFU0939F1ZV") == "Maharashtra"
    assert set(STATE_CODES) == {f"{code:02}" for code in range(1, 39)} | {"97"}


def test_make_gstin_known_checksum() -> None:
    assert make_gstin("27", "AAPFU0939F") == "27AAPFU0939F1ZV"
    assert is_valid_gstin(make_gstin("07", "ABCDE1234F", "A"))


@pytest.mark.parametrize("value", ["", "27AAPFU0939F1Z", "27AAPFU0939F1ZVV", "27AAPFU0939F0ZV"])
def test_invalid_gstin(value: str) -> None:
    assert not is_valid_gstin(value)


@pytest.mark.parametrize(
    ("state", "pan", "entity"),
    [("99", "ABCDE1234F", "1"), ("07", "bad-pan", "1"), ("07", "ABCDE1234F", "0")],
)
def test_make_gstin_rejects_invalid_parts(state: str, pan: str, entity: str) -> None:
    with pytest.raises(ValueError):
        make_gstin(state, pan, entity)


def test_state_of_rejects_invalid_gstin() -> None:
    with pytest.raises(ValueError):
        state_of("27AAPFU0939F1Z0")
