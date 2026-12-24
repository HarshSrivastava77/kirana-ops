import random
import string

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


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("27AAPFU0939F1Z0", id="wrong-checksum"),
        pytest.param("27aapfu0939f1zv", id="lowercase"),
        pytest.param("00AAPFU0939F1ZV", id="state-00"),
        pytest.param("39AAPFU0939F1ZV", id="state-39"),
        pytest.param("27A1PFU0939F1ZV", id="pan-letter-position"),
        pytest.param("27AAPFUO939F1ZV", id="pan-digit-position"),
        pytest.param("27AAPFU0939F1AV", id="char-14-not-Z"),
    ],
)
def test_gstin_format_and_checksum_edges(value: str) -> None:
    assert not is_valid_gstin(value)


def test_make_gstin_round_trip_ten_seeded_pans() -> None:
    rng = random.Random(42)
    for _ in range(10):
        pan = (
            "".join(rng.choices(string.ascii_uppercase, k=5))
            + "".join(rng.choices(string.digits, k=4))
            + rng.choice(string.ascii_uppercase)
        )
        state_code = rng.choice(sorted(STATE_CODES))
        entity = rng.choice(string.digits[1:] + string.ascii_uppercase)
        gstin = make_gstin(state_code, pan, entity)
        assert is_valid_gstin(gstin)
        assert gstin[:2] == state_code
        assert gstin[2:12] == pan
        assert gstin[12:14] == entity + "Z"
        assert state_of(gstin) == STATE_CODES[state_code]
