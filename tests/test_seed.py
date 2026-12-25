from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine, Numeric, create_engine, func, select
from sqlalchemy.orm import Session

from kirana.config import Settings
from kirana.db import session as db_session
from kirana.db.schema import Base, Invoice, LedgerEntry, LedgerEntryLine, Outbox, Supplier
from kirana.db.seed import SeedIssue, load_invoices, seed_database
from kirana.domain.gstin import is_valid_gstin
from kirana.domain.rates import load_rates, rate_for_hsn

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EXPECTED_COUNTS = {
    "missing_in_ledger": 2,
    "amount_mismatch": 2,
    "duplicate": 1,
    "wrong_tax_slab": 2,
    "gstin_mismatch": 1,
}


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    with engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    yield engine
    engine.dispose()


def test_schema_columns_and_money_types(engine: Engine) -> None:
    db_session.init_db(engine)
    assert set(Base.metadata.tables) == {
        "suppliers",
        "ledger_entries",
        "ledger_entry_lines",
        "invoices",
        "outbox",
        "threads",
    }
    assert Supplier.__table__.c.gstin.unique
    assert LedgerEntry.__table__.c.supplier_id.foreign_keys
    assert "recorded_rate" not in LedgerEntry.__table__.c
    assert LedgerEntryLine.__table__.c.ledger_entry_id.foreign_keys
    line_taxable = LedgerEntryLine.__table__.c.taxable.type
    assert isinstance(line_taxable, Numeric)
    assert (line_taxable.precision, line_taxable.scale) == (12, 2)
    for name in ("taxable", "cgst", "sgst", "igst", "total"):
        column_type = LedgerEntry.__table__.c[name].type
        assert isinstance(column_type, Numeric)
        assert (column_type.precision, column_type.scale) == (12, 2)


def test_seed_has_exactly_eight_problems_matching_truth(engine: Engine, tmp_path: Path) -> None:
    truth_path = tmp_path / "recon_truth.jsonl"
    issues = seed_database(engine, data_dir=DATA_DIR, truth_path=truth_path)
    assert len(issues) == 8
    assert Counter(issue.type for issue in issues) == EXPECTED_COUNTS
    assert len({issue.invoice_no for issue in issues}) == 8
    saved = [SeedIssue.model_validate_json(line) for line in truth_path.read_text().splitlines()]
    assert saved == issues
    assert b"\r" not in truth_path.read_bytes()
    assert truth_path.read_bytes().endswith(b"\n")
    slab_truth = {issue.invoice_no: issue for issue in saved if issue.type == "wrong_tax_slab"}
    valid_slabs = {rate.rate for rate in load_rates()}

    detected: list[tuple[str, str, str]] = []
    with Session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Supplier)) == 9
        assert session.scalar(select(func.count()).select_from(LedgerEntry)) == 19
        assert session.scalar(select(func.count()).select_from(Invoice)) == 0
        assert session.scalar(select(func.count()).select_from(Outbox)) == 0
        for invoice in load_invoices(DATA_DIR):
            rows = session.execute(
                select(LedgerEntry, Supplier)
                .join(Supplier)
                .where(LedgerEntry.invoice_no == invoice.invoice_no)
            ).all()
            key = (invoice.invoice_no, invoice.supplier_gstin)
            if not rows:
                detected.append((*key, "missing_in_ledger"))
                continue
            if len(rows) > 1:
                detected.append((*key, "duplicate"))
            for entry, supplier in rows:
                assert isinstance(entry.total, Decimal)
                assert entry.taxable == invoice.taxable_total
                assert (entry.cgst, entry.sgst, entry.igst) == (
                    invoice.cgst,
                    invoice.sgst,
                    invoice.igst,
                )
                if entry.total != invoice.grand_total:
                    difference = abs(entry.total - invoice.grand_total)
                    assert Decimal("50.00") <= difference <= Decimal("500.00")
                    detected.append((*key, "amount_mismatch"))
                assert len(entry.lines) == len(invoice.line_items)
                for recorded_line, original_line in zip(
                    entry.lines, invoice.line_items, strict=True
                ):
                    assert recorded_line.hsn == original_line.hsn
                    assert recorded_line.taxable == original_line.taxable_value
                    expected_rate = rate_for_hsn(original_line.hsn)
                    assert expected_rate is not None
                    if recorded_line.recorded_rate != expected_rate.rate:
                        issue = slab_truth[invoice.invoice_no]
                        assert issue.hsn == original_line.hsn
                        assert issue.expected == expected_rate.rate
                        assert issue.found == recorded_line.recorded_rate
                        assert recorded_line.recorded_rate in valid_slabs
                        assert issue.hsn in issue.details
                        detected.append((*key, "wrong_tax_slab"))
                if supplier.gstin != invoice.supplier_gstin:
                    assert not is_valid_gstin(supplier.gstin)
                    differences = sum(
                        a != b for a, b in zip(supplier.gstin, invoice.supplier_gstin, strict=True)
                    )
                    assert differences == 1
                    detected.append((*key, "gstin_mismatch"))
    assert sorted(detected) == sorted(
        (issue.invoice_no, issue.supplier_gstin, issue.type) for issue in saved
    )


def test_seed_is_idempotent(engine: Engine, tmp_path: Path) -> None:
    truth_path = tmp_path / "recon_truth.jsonl"
    first = seed_database(engine, data_dir=DATA_DIR, truth_path=truth_path)
    first_bytes = truth_path.read_bytes()
    with Session(engine) as session:
        first_rows = session.execute(select(LedgerEntry.__table__).order_by(LedgerEntry.id)).all()
        first_lines = session.execute(
            select(LedgerEntryLine.__table__).order_by(LedgerEntryLine.id)
        ).all()
    second = seed_database(engine, data_dir=DATA_DIR, truth_path=truth_path)
    assert second == first
    assert truth_path.read_bytes() == first_bytes
    with Session(engine) as session:
        second_rows = session.execute(select(LedgerEntry.__table__).order_by(LedgerEntry.id)).all()
        assert second_rows == first_rows
        second_lines = session.execute(
            select(LedgerEntryLine.__table__).order_by(LedgerEntryLine.id)
        ).all()
        assert second_lines == first_lines


def test_clean_mixed_rate_invoice_has_no_wrong_slab(engine: Engine, tmp_path: Path) -> None:
    issues = seed_database(engine, data_dir=DATA_DIR, truth_path=tmp_path / "truth.jsonl")
    assert not any(issue.invoice_no == "INV-1001" for issue in issues)
    original = next(
        invoice for invoice in load_invoices(DATA_DIR) if invoice.invoice_no == "INV-1001"
    )
    with Session(engine) as session:
        entry = session.scalars(
            select(LedgerEntry).where(LedgerEntry.invoice_no == "INV-1001")
        ).one()
        assert {line.recorded_rate for line in entry.lines} == {Decimal("18"), Decimal("5")}
        assert [(line.hsn, line.taxable, line.recorded_rate) for line in entry.lines] == [
            (line.hsn, line.taxable_value, line.gst_rate) for line in original.line_items
        ]


def test_outbox_defaults(engine: Engine) -> None:
    db_session.init_db(engine)
    with Session(engine) as session, session.begin():
        row = Outbox(
            thread_id="thread-1",
            kind="send_whatsapp",
            to_gstin="test-gstin",
            to_phone="+91 9000000000",
            invoice_no="INV-1001",
            body="Please check the total.",
        )
        session.add(row)
        session.flush()
        assert row.status == "queued"
        assert row.edited is False
        assert row.created_at is not None


def test_session_factory_uses_configured_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, database_url="sqlite+pysqlite:///:memory:")
    db_session.get_session_factory.cache_clear()
    db_session.get_engine.cache_clear()
    monkeypatch.setattr(db_session, "get_settings", lambda: settings)
    engine = db_session.get_engine()
    try:
        assert engine.pool._pre_ping is True
        assert db_session.get_engine() is engine
        db_session.init_db()
        factory = db_session.get_session_factory()
        assert db_session.get_session_factory() is factory
        with factory() as session:
            assert session.get_bind() is engine
    finally:
        engine.dispose()
        db_session.get_session_factory.cache_clear()
        db_session.get_engine.cache_clear()
