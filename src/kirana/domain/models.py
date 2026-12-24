from datetime import date
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    StrictBool,
    model_validator,
)

from kirana.domain.gstin import STATE_CODES, is_valid_gstin
from kirana.domain.tax import money


def _decimal_input(value: object) -> object:
    if isinstance(value, (float, bool)):
        raise ValueError("Decimal values must not use floats or booleans")
    return value


def _gstin(value: str) -> str:
    if not is_valid_gstin(value):
        raise ValueError("Invalid GSTIN")
    return value


DecimalValue = Annotated[Decimal, BeforeValidator(_decimal_input), Field(allow_inf_nan=False)]
Money = Annotated[DecimalValue, Field(ge=0), AfterValidator(money)]
Gstin = Annotated[str, AfterValidator(_gstin)]


class LineItem(BaseModel):
    description: str
    hsn: str = Field(pattern=r"^[0-9]{4,8}$")
    qty: DecimalValue = Field(gt=0)
    unit_price: Money
    taxable_value: Money
    gst_rate: DecimalValue = Field(ge=0)

    @model_validator(mode="after")
    def validate_taxable_value(self) -> Self:
        if abs(self.taxable_value - money(self.qty * self.unit_price)) > Decimal("0.01"):
            raise ValueError("Line taxable value does not match quantity times unit price")
        return self


class InvoiceData(BaseModel):
    invoice_no: str
    invoice_date: date
    supplier_name: str
    supplier_gstin: Gstin
    buyer_gstin: Gstin
    place_of_supply_state_code: str
    line_items: list[LineItem] = Field(min_length=1)
    taxable_total: Money
    cgst: Money
    sgst: Money
    igst: Money
    grand_total: Money

    @model_validator(mode="after")
    def validate_totals_and_supply(self) -> Self:
        if self.place_of_supply_state_code not in STATE_CODES:
            raise ValueError("Invalid place of supply state code")
        line_total = sum((line.taxable_value for line in self.line_items), Decimal("0.00"))
        if abs(line_total - self.taxable_total) > Decimal("1.00"):
            raise ValueError("Taxable total does not match line items")
        if self.supplier_gstin[:2] == self.place_of_supply_state_code:
            if self.igst != 0 or self.cgst != self.sgst:
                raise ValueError("Intra-state invoice requires equal CGST/SGST and zero IGST")
        elif self.cgst != 0 or self.sgst != 0 or self.igst <= 0:
            raise ValueError("Inter-state invoice requires zero CGST/SGST and positive IGST")
        total = self.taxable_total + self.cgst + self.sgst + self.igst
        if abs(total - self.grand_total) > Decimal("1.00"):
            raise ValueError("Grand total does not match taxable total plus taxes")
        return self


IssueType = Literal[
    "missing_in_ledger", "amount_mismatch", "duplicate", "wrong_tax_slab", "gstin_mismatch"
]


class ReconIssue(BaseModel):
    type: IssueType
    invoice_no: str
    supplier_gstin: str
    details: str
    expected: str
    found: str


class ReconReport(BaseModel):
    issues: list[ReconIssue]
    matched_count: int = Field(ge=0)
    checked_count: int = Field(ge=0)


class PendingAction(BaseModel):
    kind: Literal["send_whatsapp"]
    to_gstin: Gstin
    to_phone: str
    invoice_no: str
    body: str
    approved: StrictBool = False
    edited: StrictBool = False


class Route(BaseModel):
    next: Literal["extractor", "reconciler", "gst_qa", "comms", "FINISH"]
    reason: str = Field(max_length=200)
    out_of_scope: StrictBool = False
