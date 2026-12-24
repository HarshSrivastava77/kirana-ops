import json
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pymupdf
import pytest
from pydantic import BaseModel

from kirana.domain.gstin import is_valid_gstin
from kirana.domain.models import InvoiceData
from kirana.domain.rates import load_rates
from kirana.domain.tax import compute_tax, money

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gen_invoices.py"


class TruthInvoice(InvoiceData):
    layout: Literal["A", "B"]
    file_name: str


class Supplier(BaseModel):
    name: str
    gstin: str
    state_code: str
    phone: str
    email: str


def run_generator(output_dir: Path) -> None:
    subprocess.run(
        [sys.executable, str(SCRIPT), "--output-dir", str(output_dir)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=output_dir.parent,
    )


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output_dir = tmp_path_factory.mktemp("invoices") / "data"
    run_generator(output_dir)
    return output_dir


def read_truth(output_dir: Path) -> list[TruthInvoice]:
    return [
        TruthInvoice.model_validate_json(line)
        for line in (output_dir / "invoices_truth.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_generator_is_deterministic(generated: Path, tmp_path: Path) -> None:
    second = tmp_path / "data"
    run_generator(second)
    for name in ("invoices_truth.jsonl", "suppliers.json"):
        assert (generated / name).read_bytes() == (second / name).read_bytes()
    for original in (generated / "invoices").glob("*.pdf"):
        assert original.read_bytes() == (second / "invoices" / original.name).read_bytes()


def test_json_outputs_use_lf_newlines(generated: Path) -> None:
    for name in ("invoices_truth.jsonl", "suppliers.json"):
        content = (generated / name).read_bytes()
        assert b"\r" not in content
        assert content.endswith(b"\n")


def test_twenty_valid_invoices_and_alternating_layouts(generated: Path) -> None:
    invoices = read_truth(generated)
    assert len(invoices) == 20
    assert len(list((generated / "invoices").glob("*.pdf"))) == 20
    assert [invoice.invoice_no for invoice in invoices] == [f"INV-{n}" for n in range(1001, 1021)]
    assert [invoice.layout for invoice in invoices] == ["A", "B"] * 10
    assert all(
        (invoice.invoice_date.year, invoice.invoice_date.month) == (2026, 11)
        for invoice in invoices
    )
    assert all(2 <= len(invoice.line_items) <= 6 for invoice in invoices)
    assert len({invoice.buyer_gstin for invoice in invoices}) == 1
    assert all(invoice.buyer_gstin.startswith("07") for invoice in invoices)


def test_suppliers_and_both_tax_jurisdictions(generated: Path) -> None:
    suppliers = [
        Supplier.model_validate(row)
        for row in json.loads((generated / "suppliers.json").read_text(encoding="utf-8"))
    ]
    assert len(suppliers) == len({supplier.gstin for supplier in suppliers}) == 8
    counts = Counter(supplier.state_code for supplier in suppliers)
    assert len(counts) == 5 and counts["07"] >= 3
    for supplier in suppliers:
        assert is_valid_gstin(supplier.gstin)
        assert supplier.gstin.startswith(supplier.state_code)
        assert re.fullmatch(r"\+91 9[0-9]{9}", supplier.phone)
        assert "@" in supplier.email
    invoices = read_truth(generated)
    assert {invoice.supplier_gstin for invoice in invoices} == {s.gstin for s in suppliers}
    assert any(invoice.cgst > 0 and invoice.sgst > 0 for invoice in invoices)
    assert any(invoice.igst > 0 for invoice in invoices)


def test_items_and_tax_match_source_rates(generated: Path) -> None:
    rates = {(row.description, row.hsn, row.rate) for row in load_rates()}
    for invoice in read_truth(generated):
        intra = invoice.supplier_gstin[:2] == invoice.place_of_supply_state_code
        splits = []
        for line in invoice.line_items:
            assert (line.description, line.hsn, line.gst_rate) in rates
            assert line.taxable_value == money(line.qty * line.unit_price)
            splits.append(compute_tax(line.taxable_value, line.gst_rate, intra))
        for field in ("cgst", "sgst", "igst"):
            assert getattr(invoice, field) == sum(
                (getattr(split, field) for split in splits), Decimal("0.00")
            )
        assert invoice.taxable_total == sum(line.taxable_value for line in invoice.line_items)
        assert invoice.grand_total == (
            invoice.taxable_total + invoice.cgst + invoice.sgst + invoice.igst
        )


def test_supplier_names_use_wholesale_trade_styles(generated: Path) -> None:
    suppliers = [
        Supplier.model_validate(row)
        for row in json.loads((generated / "suppliers.json").read_text(encoding="utf-8"))
    ]
    for supplier in suppliers:
        assert re.fullmatch(r"\S+ (Traders|Distributors|Wholesale Foods)", supplier.name)
    names = {supplier.gstin: supplier.name for supplier in suppliers}
    for invoice in read_truth(generated):
        assert invoice.supplier_name == names[invoice.supplier_gstin]


@pytest.mark.parametrize("index", range(20), ids=lambda index: f"INV-{1001 + index}")
def test_pdf_has_selectable_invoice_text(generated: Path, index: int) -> None:
    invoice = read_truth(generated)[index]
    assert invoice.file_name == f"{invoice.invoice_no}.pdf"
    with pymupdf.open(generated / "invoices" / invoice.file_name) as document:
        assert len(document) == 1
        page = document[0]
        text = page.get_text()
        assert invoice.invoice_no in text
        assert f"{invoice.grand_total:.2f}" in text
        assert invoice.supplier_gstin in text
        assert invoice.buyer_gstin in text
        assert not page.get_images()


def test_sample_copies(generated: Path) -> None:
    names = {f"INV-{number}.pdf" for number in (1001, 1004, 1009)}
    assert {path.name for path in (generated / "samples").iterdir()} == names
    for name in names:
        assert (generated / "samples" / name).read_bytes() == (
            generated / "invoices" / name
        ).read_bytes()
