import ast
import inspect
from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import BaseModel
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from kirana.db import repo
from kirana.db.schema import LedgerEntry, Supplier
from kirana.db.seed import load_invoices, seed_database


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Engine]:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    seed_database(engine, truth_path=tmp_path / "recon_truth.jsonl")
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(repo, "get_session_factory", lambda: factory)
    yield engine
    engine.dispose()


def test_get_supplier_by_gstin(database: Engine) -> None:
    invoice = load_invoices()[0]
    supplier = repo.get_supplier_by_gstin(invoice.supplier_gstin)
    assert isinstance(supplier, BaseModel)
    assert supplier.gstin == invoice.supplier_gstin
    assert supplier.name == invoice.supplier_name
    assert supplier.state_code == "07"
    assert supplier.phone and supplier.email
    assert not hasattr(supplier, "_sa_instance_state")
    assert repo.get_supplier_by_gstin("unknown") is None


def test_find_entries_filters_invoice_and_supplier(database: Engine) -> None:
    invoice = load_invoices()[0]
    entries = repo.find_ledger_entries(invoice.invoice_no, invoice.supplier_gstin)
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, BaseModel)
    assert entry.invoice_no == invoice.invoice_no
    assert entry.supplier_gstin == invoice.supplier_gstin
    assert entry.total == invoice.grand_total
    assert entry.invoice_date == invoice.invoice_date
    assert [(line.hsn, line.taxable, line.recorded_rate) for line in entry.lines] == [
        (line.hsn, line.taxable_value, line.gst_rate) for line in invoice.line_items
    ]
    assert {line.recorded_rate for line in entry.lines} == {Decimal("18"), Decimal("5")}
    assert repo.find_ledger_entries(invoice.invoice_no, "unknown") == []
    assert repo.find_ledger_entries("unknown", invoice.supplier_gstin) == []


def test_find_entries_preserves_duplicates(database: Engine) -> None:
    invoice = next(item for item in load_invoices() if item.invoice_no == "INV-1017")
    entries = repo.find_ledger_entries(invoice.invoice_no, invoice.supplier_gstin)
    assert len(entries) == 2
    assert entries[0].id != entries[1].id
    assert [line.hsn for line in entries[0].lines] == [line.hsn for line in entries[1].lines]


def test_invoice_no_lookup_returns_linked_gstin_and_line_rates(database: Engine) -> None:
    invoice = next(item for item in load_invoices() if item.invoice_no == "INV-1002")
    assert repo.find_ledger_entries(invoice.invoice_no, invoice.supplier_gstin) == []
    entries = repo.find_ledger_entries_by_invoice_no(invoice.invoice_no)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.invoice_no == invoice.invoice_no
    assert entry.supplier_gstin != invoice.supplier_gstin
    assert [(line.hsn, line.taxable, line.recorded_rate) for line in entry.lines] == [
        (line.hsn, line.taxable_value, line.gst_rate) for line in invoice.line_items
    ]
    database.dispose()
    assert isinstance(entry, BaseModel) and entry.model_dump_json()
    assert all(isinstance(line, BaseModel) for line in entry.lines)


def test_invoice_no_lookup_preserves_duplicates_and_missing_results(database: Engine) -> None:
    entries = repo.find_ledger_entries_by_invoice_no("INV-1017")
    assert len(entries) == 2
    assert entries[0].id < entries[1].id
    assert entries[0].supplier_gstin == entries[1].supplier_gstin
    assert repo.find_ledger_entries_by_invoice_no("INV-1004") == []
    assert repo.find_ledger_entries_by_invoice_no("INV-1005") == []
    assert repo.find_ledger_entries_by_invoice_no("unknown") == []


def test_list_entries_for_supplier(database: Engine) -> None:
    gstin = load_invoices()[0].supplier_gstin
    with Session(database) as session:
        expected_ids = session.scalars(
            select(LedgerEntry.id)
            .join(Supplier)
            .where(Supplier.gstin == gstin)
            .order_by(LedgerEntry.id)
        ).all()
    entries = repo.list_entries_for_supplier(gstin)
    assert [entry.id for entry in entries] == expected_ids
    assert all(entry.supplier_gstin == gstin and entry.lines for entry in entries)
    assert repo.list_entries_for_supplier("unknown") == []


def test_summary_aggregates_entries_without_multiplying_by_lines(database: Engine) -> None:
    with Session(database) as session:
        entries = session.scalars(select(LedgerEntry)).all()
        expected = {
            field: sum((getattr(entry, field) for entry in entries), Decimal("0.00"))
            for field in ("taxable", "cgst", "sgst", "igst", "total")
        }
    summary = repo.ledger_summary("2026-11")
    assert isinstance(summary, BaseModel)
    assert summary.month == "2026-11"
    assert summary.entry_count == 19
    for field, amount in expected.items():
        actual = getattr(summary, field)
        assert isinstance(actual, Decimal)
        assert actual == amount
        assert actual.as_tuple().exponent == -2


def test_summary_empty_month_returns_decimal_zeros(database: Engine) -> None:
    summary = repo.ledger_summary("2026-10")
    assert summary.entry_count == 0
    for field in ("taxable", "cgst", "sgst", "igst", "total"):
        assert getattr(summary, field) == Decimal("0.00")
        assert getattr(summary, field).as_tuple().exponent == -2


def test_summary_month_boundaries(database: Engine) -> None:
    with Session(database) as session, session.begin():
        supplier_id = session.scalar(select(Supplier.id).order_by(Supplier.id))
        for day in (date(2026, 12, 1), date(2026, 12, 31), date(2027, 1, 1)):
            session.add(
                LedgerEntry(
                    supplier_id=supplier_id,
                    invoice_no=f"BOUNDARY-{day}",
                    invoice_date=day,
                    taxable=Decimal("100.00"),
                    cgst=Decimal("2.50"),
                    sgst=Decimal("2.50"),
                    igst=Decimal("0.00"),
                    total=Decimal("105.00"),
                )
            )
    december = repo.ledger_summary("2026-12")
    assert december.entry_count == 2
    assert december.total == Decimal("210.00")
    assert repo.ledger_summary("2027-01").entry_count == 1


@pytest.mark.parametrize(
    "month", ["2026-00", "2026-13", "2026-1", "2026-11-01", "0000-11", "' OR 1=1 --"]
)
def test_summary_rejects_invalid_month(database: Engine, month: str) -> None:
    with pytest.raises(ValueError):
        repo.ledger_summary(month)


def test_returned_data_survives_database_disposal(database: Engine) -> None:
    invoice = load_invoices()[0]
    entry = repo.find_ledger_entries(invoice.invoice_no, invoice.supplier_gstin)[0]
    database.dispose()
    assert entry.lines
    assert all(isinstance(line, BaseModel) for line in entry.lines)
    assert entry.model_dump_json()
    assert not hasattr(entry, "_sa_instance_state")
    assert all(not hasattr(line, "_sa_instance_state") for line in entry.lines)


def test_each_function_opens_and_closes_its_own_session(
    database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[Session] = []

    class TrackedSession(Session):
        def close(self) -> None:
            closed.append(self)
            super().close()

    factory = sessionmaker(bind=database, class_=TrackedSession)
    monkeypatch.setattr(repo, "get_session_factory", lambda: factory)
    invoice = load_invoices()[0]
    repo.get_supplier_by_gstin(invoice.supplier_gstin)
    repo.find_ledger_entries(invoice.invoice_no, invoice.supplier_gstin)
    repo.find_ledger_entries_by_invoice_no(invoice.invoice_no)
    repo.list_entries_for_supplier(invoice.supplier_gstin)
    repo.ledger_summary("2026-11")
    assert len(closed) == len({id(session) for session in closed}) == 5


def test_repository_executes_only_selects(database: Engine) -> None:
    statements: list[str] = []

    def capture(
        connection: object,
        cursor: object,
        statement: str,
        parameters: object,
        context: object,
        executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(database, "before_cursor_execute", capture)
    try:
        invoice = load_invoices()[0]
        repo.get_supplier_by_gstin(invoice.supplier_gstin)
        repo.find_ledger_entries(invoice.invoice_no, invoice.supplier_gstin)
        repo.find_ledger_entries_by_invoice_no(invoice.invoice_no)
        repo.list_entries_for_supplier(invoice.supplier_gstin)
        repo.ledger_summary("2026-11")
    finally:
        event.remove(database, "before_cursor_execute", capture)
    assert statements
    assert all(statement.lstrip().upper().startswith("SELECT") for statement in statements)


def test_repository_source_has_no_write_calls() -> None:
    tree = ast.parse(inspect.getsource(repo))
    forbidden = {"insert", "update", "delete", "add", "add_all", "commit", "flush", "merge"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden
            elif isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden
