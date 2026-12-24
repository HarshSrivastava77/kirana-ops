from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from kirana.domain.gstin import make_gstin
from kirana.domain.models import (
    InvoiceData,
    LineItem,
    PendingAction,
    ReconIssue,
    ReconReport,
    Route,
)
from kirana.domain.rates import load_rates, rate_for_hsn, search_rates


@pytest.fixture
def line_item() -> LineItem:
    return LineItem(
        description="Rice",
        hsn="1006",
        qty="2",
        unit_price="50",
        taxable_value="100",
        gst_rate="5",
    )


@pytest.fixture
def invoice(line_item: LineItem) -> InvoiceData:
    return InvoiceData(
        invoice_no="INV-1001",
        invoice_date="2026-12-22",
        supplier_name="Test supplier",
        supplier_gstin=make_gstin("07", "ABCDE1234F"),
        buyer_gstin=make_gstin("07", "PQRST1234U"),
        place_of_supply_state_code="07",
        line_items=[line_item],
        taxable_total="100",
        cgst="2.50",
        sgst="2.50",
        igst="0",
        grand_total="105",
    )


def test_valid_invoice_round_trip(invoice: InvoiceData) -> None:
    assert invoice.invoice_date == date(2026, 12, 22)
    assert invoice.taxable_total == Decimal("100.00")
    assert invoice.taxable_total.as_tuple().exponent == -2
    assert InvoiceData.model_validate_json(invoice.model_dump_json()) == invoice


def test_valid_inter_state_invoice(invoice: InvoiceData) -> None:
    values = invoice.model_dump()
    values.update(place_of_supply_state_code="27", cgst="0", sgst="0", igst="5")
    assert InvoiceData.model_validate(values).igst == Decimal("5.00")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("supplier_gstin", "invalid"),
        ("buyer_gstin", "invalid"),
        ("place_of_supply_state_code", "99"),
        ("taxable_total", "110"),
        ("grand_total", "120"),
        ("cgst", "3"),
        ("igst", "-1"),
    ],
)
def test_invalid_invoice(invoice: InvoiceData, field: str, value: str) -> None:
    values = invoice.model_dump()
    values[field] = value
    with pytest.raises(ValidationError):
        InvoiceData.model_validate(values)


def test_inter_state_rejects_split_tax(invoice: InvoiceData) -> None:
    values = invoice.model_dump()
    values["place_of_supply_state_code"] = "27"
    with pytest.raises(ValidationError):
        InvoiceData.model_validate(values)


@pytest.mark.parametrize(
    ("field", "value"),
    [("qty", "0"), ("unit_price", "-1"), ("taxable_value", "101"), ("gst_rate", "-1")],
)
def test_invalid_line_item(line_item: LineItem, field: str, value: str) -> None:
    values = line_item.model_dump()
    values[field] = value
    with pytest.raises(ValidationError):
        LineItem.model_validate(values)


def test_reconciliation_models(invoice: InvoiceData) -> None:
    issue = ReconIssue(
        type="amount_mismatch",
        invoice_no=invoice.invoice_no,
        supplier_gstin=invoice.supplier_gstin,
        details="Total differs",
        expected="105.00",
        found="110.00",
    )
    report = ReconReport(issues=[issue], matched_count=0, checked_count=1)
    assert ReconReport.model_validate_json(report.model_dump_json()) == report
    with pytest.raises(ValidationError):
        ReconIssue.model_validate({**issue.model_dump(), "type": "unknown"})


def test_pending_action_defaults(invoice: InvoiceData) -> None:
    action = PendingAction(
        kind="send_whatsapp",
        to_gstin=invoice.supplier_gstin,
        to_phone="+910000000000",
        invoice_no=invoice.invoice_no,
        body="Please check the total.",
    )
    assert action.approved is False
    assert action.edited is False
    with pytest.raises(ValidationError):
        PendingAction.model_validate({**action.model_dump(), "approved": "yes"})


def test_route_validation() -> None:
    route = Route(next="extractor", reason="Read uploaded invoices")
    assert route.next == "extractor" and route.out_of_scope is False
    with pytest.raises(ValidationError):
        Route(next="unknown", reason="Invalid route")
    with pytest.raises(ValidationError):
        Route(next="FINISH", reason="x" * 201)


def test_route_out_of_scope_round_trip() -> None:
    route = Route(next="FINISH", reason="Unsupported request", out_of_scope=True)
    assert Route.model_validate_json(route.model_dump_json()).out_of_scope is True


@pytest.mark.parametrize("value", ["true", "false", 1, 0])
def test_route_out_of_scope_requires_boolean(value: str | int) -> None:
    with pytest.raises(ValidationError):
        Route(next="FINISH", reason="Unsupported request", out_of_scope=value)


def test_rates_loaded_once_with_leading_zero_and_duplicate_hsns() -> None:
    rates = load_rates()
    assert load_rates() is rates
    assert len(rates) == 30
    assert any(row.hsn == "0713" for row in rates)
    assert len([row for row in rates if row.hsn == "3305"]) == 2
    assert all(isinstance(row.rate, Decimal) and row.source for row in rates)


def test_rate_exact_prefix_and_unknown() -> None:
    exact = rate_for_hsn("1006")
    assert exact is not None and exact.rate == Decimal("5")
    assert rate_for_hsn("10063090") == exact
    assert rate_for_hsn("9999") is None


def test_rate_search_whole_word_case_and_limit() -> None:
    assert search_rates("RICE")[0].hsn == "1006"
    assert search_rates("rice?")[0].hsn == "1006"
    assert search_rates("ric") == []
    assert search_rates("") == []
    assert len(search_rates("and")) == 5


@pytest.mark.parametrize("field", ["taxable_total", "grand_total"])
@pytest.mark.parametrize("delta", ["1.00", "-1.00", "1.01", "-1.01"])
def test_invoice_total_tolerance_edges(invoice: InvoiceData, field: str, delta: str) -> None:
    values = invoice.model_dump()
    difference = Decimal(delta)
    values[field] += difference
    if field == "taxable_total":
        values["grand_total"] += difference
    if abs(difference) == Decimal("1.00"):
        validated = InvoiceData.model_validate(values)
        assert getattr(validated, field) == values[field]
    else:
        message = "Taxable total" if field == "taxable_total" else "Grand total"
        with pytest.raises(ValidationError, match=message):
            InvoiceData.model_validate(values)


def test_intra_state_invoice_rejects_positive_igst(invoice: InvoiceData) -> None:
    values = invoice.model_dump()
    values.update(igst=Decimal("5.00"), grand_total=Decimal("110.00"))
    with pytest.raises(ValidationError, match="Intra-state"):
        InvoiceData.model_validate(values)


def test_invoice_rejects_empty_line_items(invoice: InvoiceData) -> None:
    values = invoice.model_dump()
    values["line_items"] = []
    with pytest.raises(ValidationError) as exc_info:
        InvoiceData.model_validate(values)
    assert any(
        error["loc"] == ("line_items",) and error["type"] == "too_short"
        for error in exc_info.value.errors()
    )
