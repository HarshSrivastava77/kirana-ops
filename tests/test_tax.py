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
