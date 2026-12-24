from decimal import Decimal

import pytest

from kirana.domain.tax import TaxSplit, compute_tax, money


def test_money_rounds_half_up() -> None:
    assert money("12.345") == Decimal("12.35")
    assert money("12").as_tuple().exponent == -2


def test_intra_state_tax() -> None:
    result = compute_tax(Decimal("100"), Decimal("5"), intra_state=True)
    assert result == TaxSplit(
        cgst=Decimal("2.50"),
        sgst=Decimal("2.50"),
        igst=Decimal("0.00"),
        total_tax=Decimal("5.00"),
    )


def test_inter_state_tax() -> None:
    result = compute_tax(Decimal("100"), Decimal("5"), intra_state=False)
    assert result.cgst == result.sgst == Decimal("0.00")
    assert result.igst == result.total_tax == Decimal("5.00")


@pytest.mark.parametrize("taxable,rate", [("-1", "5"), ("100", "-1")])
def test_negative_tax_inputs_rejected(taxable: str, rate: str) -> None:
    with pytest.raises(ValueError):
        compute_tax(Decimal(taxable), Decimal(rate), intra_state=True)


def test_money_rejects_float() -> None:
    with pytest.raises(ValueError):
        money(1.5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("taxable", "rate", "intra_state", "cgst", "sgst", "igst", "total"),
    [
        ("100", "0", True, "0.00", "0.00", "0.00", "0.00"),
        ("100", "0", False, "0.00", "0.00", "0.00", "0.00"),
        ("100", "18", True, "9.00", "9.00", "0.00", "18.00"),
        ("100", "18", False, "0.00", "0.00", "18.00", "18.00"),
        ("100.05", "5", True, "2.50", "2.50", "0.00", "5.00"),
        ("100.20", "5", True, "2.51", "2.51", "0.00", "5.02"),
        ("100.20", "5", False, "0.00", "0.00", "5.01", "5.01"),
        (
            "999999999999.99",
            "18",
            True,
            "90000000000.00",
            "90000000000.00",
            "0.00",
            "180000000000.00",
        ),
        (
            "999999999999.99",
            "18",
            False,
            "0.00",
            "0.00",
            "180000000000.00",
            "180000000000.00",
        ),
    ],
)
def test_tax_rate_rounding_and_size_edges(
    taxable: str,
    rate: str,
    intra_state: bool,
    cgst: str,
    sgst: str,
    igst: str,
    total: str,
) -> None:
    result = compute_tax(Decimal(taxable), Decimal(rate), intra_state)
    assert result == TaxSplit(
        cgst=Decimal(cgst), sgst=Decimal(sgst), igst=Decimal(igst), total_tax=Decimal(total)
    )
    assert all(value.as_tuple().exponent == -2 for value in result.model_dump().values())
