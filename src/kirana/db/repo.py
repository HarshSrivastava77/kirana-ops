import re
from calendar import monthrange
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import Select, func, select
from sqlalchemy.orm import selectinload

from kirana.db.schema import LedgerEntry, Supplier
from kirana.db.session import get_session_factory
from kirana.domain.models import Money
from kirana.domain.tax import money


class SupplierData(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    id: int
    name: str
    gstin: str
    state_code: str
    phone: str
    email: str


class LedgerLineData(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    id: int
    ledger_entry_id: int
    hsn: str
    taxable: Money
    recorded_rate: Decimal


class LedgerEntryData(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    supplier_id: int
    supplier_gstin: str
    invoice_no: str
    invoice_date: date
    taxable: Money
    cgst: Money
    sgst: Money
    igst: Money
    total: Money
    lines: list[LedgerLineData]


class LedgerSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    month: str
    entry_count: int
    taxable: Money
    cgst: Money
    sgst: Money
    igst: Money
    total: Money


def _entry_data(entry: LedgerEntry, supplier_gstin: str) -> LedgerEntryData:
    return LedgerEntryData(
        id=entry.id,
        supplier_id=entry.supplier_id,
        supplier_gstin=supplier_gstin,
        invoice_no=entry.invoice_no,
        invoice_date=entry.invoice_date,
        taxable=entry.taxable,
        cgst=entry.cgst,
        sgst=entry.sgst,
        igst=entry.igst,
        total=entry.total,
        lines=[LedgerLineData.model_validate(line) for line in entry.lines],
    )


def _ledger_query(gstin: str) -> Select[tuple[LedgerEntry, str]]:
    return (
        select(LedgerEntry, Supplier.gstin)
        .join(Supplier)
        .where(Supplier.gstin == gstin)
        .options(selectinload(LedgerEntry.lines))
        .order_by(LedgerEntry.id)
    )


def get_supplier_by_gstin(gstin: str) -> SupplierData | None:
    with get_session_factory()() as session:
        supplier = session.scalar(select(Supplier).where(Supplier.gstin == gstin))
        return SupplierData.model_validate(supplier) if supplier is not None else None


def find_ledger_entries(invoice_no: str, supplier_gstin: str) -> list[LedgerEntryData]:
    statement = _ledger_query(supplier_gstin).where(LedgerEntry.invoice_no == invoice_no)
    with get_session_factory()() as session:
        return [_entry_data(entry, gstin) for entry, gstin in session.execute(statement)]


def find_ledger_entries_by_invoice_no(invoice_no: str) -> list[LedgerEntryData]:
    statement = (
        select(LedgerEntry, Supplier.gstin)
        .join(Supplier)
        .where(LedgerEntry.invoice_no == invoice_no)
        .options(selectinload(LedgerEntry.lines))
        .order_by(LedgerEntry.id)
    )
    with get_session_factory()() as session:
        return [_entry_data(entry, gstin) for entry, gstin in session.execute(statement)]


def list_entries_for_supplier(gstin: str) -> list[LedgerEntryData]:
    with get_session_factory()() as session:
        return [
            _entry_data(entry, supplier)
            for entry, supplier in session.execute(_ledger_query(gstin))
        ]


def ledger_summary(month: str) -> LedgerSummary:
    if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month) is None:
        raise ValueError("Month must use YYYY-MM format")
    year, number = (int(part) for part in month.split("-"))
    first = date(year, number, 1)
    last = date(year, number, monthrange(year, number)[1])
    fields = ("taxable", "cgst", "sgst", "igst", "total")
    statement = select(
        func.count(LedgerEntry.id).label("entry_count"),
        *(func.sum(getattr(LedgerEntry, field)).label(field) for field in fields),
    ).where(LedgerEntry.invoice_date >= first, LedgerEntry.invoice_date <= last)
    with get_session_factory()() as session:
        totals = session.execute(statement).one()
        return LedgerSummary(
            month=month,
            entry_count=totals.entry_count,
            **{field: money(getattr(totals, field) or Decimal(0)) for field in fields},
        )
