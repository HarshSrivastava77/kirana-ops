import random
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, TypeAdapter
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from kirana.db.schema import Base, LedgerEntry, LedgerEntryLine, Supplier
from kirana.db.session import init_db
from kirana.domain.models import Gstin, InvoiceData, IssueType
from kirana.domain.rates import load_rates, rate_for_hsn
from kirana.domain.tax import money

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
TRUTH_PATH = ROOT / "eval" / "recon_truth.jsonl"


class SupplierData(BaseModel):
    name: str
    gstin: Gstin
    state_code: str
    phone: str
    email: str


class SeedIssue(BaseModel):
    invoice_no: str
    supplier_gstin: Gstin
    type: IssueType
    details: str
    hsn: str | None = None
    expected: Decimal | None = None
    found: Decimal | None = None


def load_invoices(data_dir: Path = DATA_DIR) -> list[InvoiceData]:
    return [
        InvoiceData.model_validate_json(line)
        for line in (data_dir / "invoices_truth.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def seed_database(
    engine: Engine, *, data_dir: Path = DATA_DIR, truth_path: Path = TRUTH_PATH
) -> list[SeedIssue]:
    sources = TypeAdapter(list[SupplierData]).validate_json(
        (data_dir / "suppliers.json").read_bytes()
    )
    invoices = load_invoices(data_dir)
    source_gstins = {supplier.gstin for supplier in sources}
    if any(invoice.supplier_gstin not in source_gstins for invoice in invoices):
        raise ValueError("Invoice supplier is missing from source suppliers")
    rng = random.Random(42)
    problem_types: list[IssueType] = [
        "missing_in_ledger",
        "missing_in_ledger",
        "amount_mismatch",
        "amount_mismatch",
        "duplicate",
        "wrong_tax_slab",
        "wrong_tax_slab",
        "gstin_mismatch",
    ]
    selected = rng.sample(invoices, 8)
    # Reserve INV-1001 as a clean mixed-rate regression case.
    for index, invoice in enumerate(selected):
        if invoice.invoice_no == "INV-1001":
            selected[index] = next(candidate for candidate in invoices if candidate not in selected)
    problems = {
        invoice.invoice_no: kind for invoice, kind in zip(selected, problem_types, strict=True)
    }
    rates = sorted({row.rate for row in load_rates()})
    issues: list[SeedIssue] = []
    Base.metadata.drop_all(engine)
    init_db(engine)
    with Session(engine) as session, session.begin():
        suppliers = {source.gstin: Supplier(**source.model_dump()) for source in sources}
        session.add_all(suppliers.values())
        session.flush()
        for invoice in invoices:
            kind = problems.get(invoice.invoice_no)
            supplier = suppliers[invoice.supplier_gstin]
            recorded_rates: list[Decimal] = []
            for line in invoice.line_items:
                source_rate = rate_for_hsn(line.hsn)
                if source_rate is None:
                    raise ValueError("Invoice HSN is missing from source rates")
                recorded_rates.append(source_rate.rate)
            total = invoice.grand_total
            details = ""
            wrong_hsn = None
            expected = None
            found = None
            if kind == "missing_in_ledger":
                details = "Invoice has no ledger entry"
            elif kind == "amount_mismatch":
                difference = money(rng.randint(50, 500))
                total = money(total + difference)
                details = f"Ledger total exceeds invoice total by INR {difference:.2f}"
            elif kind == "duplicate":
                details = "Invoice is recorded twice for the same supplier"
            elif kind == "wrong_tax_slab":
                wrong_hsn = invoice.line_items[0].hsn
                expected = recorded_rates[0]
                found = rng.choice([rate for rate in rates if rate != expected])
                recorded_rates[0] = found
                details = f"HSN {wrong_hsn} GST rate recorded as {found}% instead of {expected}%"
            elif kind == "gstin_mismatch":
                wrong_gstin = supplier.gstin[:-1] + ("0" if supplier.gstin[-1] != "0" else "1")
                supplier = Supplier(
                    name=supplier.name,
                    gstin=wrong_gstin,
                    state_code=supplier.state_code,
                    phone=supplier.phone,
                    email=supplier.email,
                )
                session.add(supplier)
                session.flush()
                details = "Ledger row links to a supplier GSTIN with one invalid checksum character"
            if kind is not None:
                issues.append(
                    SeedIssue(
                        invoice_no=invoice.invoice_no,
                        supplier_gstin=invoice.supplier_gstin,
                        type=kind,
                        details=details,
                        hsn=wrong_hsn,
                        expected=expected,
                        found=found,
                    )
                )
            if kind == "missing_in_ledger":
                continue
            values = dict(
                supplier_id=supplier.id,
                invoice_no=invoice.invoice_no,
                invoice_date=invoice.invoice_date,
                taxable=invoice.taxable_total,
                cgst=invoice.cgst,
                sgst=invoice.sgst,
                igst=invoice.igst,
                total=total,
            )
            for _ in range(2 if kind == "duplicate" else 1):
                entry = LedgerEntry(**values)
                entry.lines = [
                    LedgerEntryLine(hsn=line.hsn, taxable=line.taxable_value, recorded_rate=rate)
                    for line, rate in zip(invoice.line_items, recorded_rates, strict=True)
                ]
                session.add(entry)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_text(
        "".join(issue.model_dump_json(exclude_none=True) + "\n" for issue in issues),
        encoding="utf-8",
        newline="\n",
    )
    return issues
