from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict

_PAISA = Decimal("0.01")


def money(x: Decimal | str | int) -> Decimal:
    if isinstance(x, (float, bool)):
        raise ValueError("Money must be a Decimal, string or integer")
    value = Decimal(x)
    if not value.is_finite():
        raise ValueError("Money must be finite")
    return value.quantize(_PAISA, rounding=ROUND_HALF_UP)


class TaxSplit(BaseModel):
    model_config = ConfigDict(frozen=True)

    cgst: Decimal
    sgst: Decimal
    igst: Decimal
    total_tax: Decimal


def compute_tax(taxable: Decimal, rate: Decimal, intra_state: bool) -> TaxSplit:
    if not isinstance(taxable, Decimal) or not isinstance(rate, Decimal):
        raise ValueError("Taxable value and rate must be Decimals")
    if not taxable.is_finite() or not rate.is_finite() or taxable < 0 or rate < 0:
        raise ValueError("Taxable value and rate must be finite and nonnegative")
    zero = money(0)
    if intra_state:
        half = money(taxable * rate / Decimal(200))
        return TaxSplit(cgst=half, sgst=half, igst=zero, total_tax=money(half + half))
    igst = money(taxable * rate / Decimal(100))
    return TaxSplit(cgst=zero, sgst=zero, igst=igst, total_tax=igst)
