import argparse
import random
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

from faker import Faker
from pydantic import BaseModel, TypeAdapter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from kirana.domain.gstin import make_gstin
from kirana.domain.models import InvoiceData, LineItem
from kirana.domain.rates import GstRate, load_rates
from kirana.domain.tax import compute_tax, money

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class Supplier(BaseModel):
    name: str
    gstin: str
    state_code: str
    phone: str
    email: str


class GeneratedInvoice(InvoiceData):
    layout: Literal["A", "B"]
    file_name: str


def make_suppliers(fake: Faker) -> list[Supplier]:
    suffixes = ("Traders", "Distributors", "Wholesale Foods")
    return [
        Supplier(
            # Reuse the company draw to preserve all subsequent seeded fields.
            name=f"{fake.company().split()[0]} {suffixes[index % len(suffixes)]}",
            gstin=make_gstin(
                state, fake.bothify("?????####?", letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            ),
            state_code=state,
            phone=fake.numerify("+91 9#########"),
            email=f"{fake.user_name()}@example.test",
        )
        for index, state in enumerate(("07", "07", "07", "27", "09", "06", "08", "27"))
    ]


def make_line(rate: GstRate, rng: random.Random) -> LineItem:
    low, high = {"kg": (25, 300), "litre": (20, 180), "piece": (10, 120), "pack": (10, 80)}[
        rate.unit
    ]
    if rate.description.startswith(("Ghee", "Butter")):
        low, high = 400, 800
    elif rate.description.startswith("Coffee"):
        low, high = 250, 600
    qty = Decimal(rng.randint(2, 12))
    price = money(Decimal(rng.randint(low * 100, high * 100)) / Decimal(100))
    return LineItem(
        description=rate.description,
        hsn=rate.hsn,
        qty=qty,
        unit_price=price,
        taxable_value=money(qty * price),
        gst_rate=rate.rate,
    )


def make_invoice(
    index: int, supplier: Supplier, buyer_gstin: str, rng: random.Random
) -> GeneratedInvoice:
    rates = load_rates()
    # Inter-state validation requires positive IGST, so include a taxable item.
    first = rng.choice([rate for rate in rates if rate.rate > 0])
    chosen = [first, *rng.sample([rate for rate in rates if rate != first], rng.randint(1, 5))]
    lines = [make_line(rate, rng) for rate in chosen]
    splits = [
        compute_tax(line.taxable_value, line.gst_rate, supplier.state_code == "07")
        for line in lines
    ]
    taxable = money(sum((line.taxable_value for line in lines), Decimal(0)))
    cgst = money(sum((split.cgst for split in splits), Decimal(0)))
    sgst = money(sum((split.sgst for split in splits), Decimal(0)))
    igst = money(sum((split.igst for split in splits), Decimal(0)))
    invoice_no = f"INV-{1001 + index}"
    return GeneratedInvoice(
        invoice_no=invoice_no,
        invoice_date=date(2026, 11, rng.randint(1, 30)),
        supplier_name=supplier.name,
        supplier_gstin=supplier.gstin,
        buyer_gstin=buyer_gstin,
        place_of_supply_state_code="07",
        line_items=lines,
        taxable_total=taxable,
        cgst=cgst,
        sgst=sgst,
        igst=igst,
        grand_total=money(taxable + cgst + sgst + igst),
        layout="A" if index % 2 == 0 else "B",
        file_name=f"{invoice_no}.pdf",
    )


def draw_header(canvas: Canvas, invoice: GeneratedInvoice, buyer_name: str) -> int:
    if invoice.layout == "A":
        canvas.setFont("Helvetica-Bold", 22)
        canvas.drawString(36, 800, "TAX INVOICE")
        canvas.setFont("Helvetica", 10)
        canvas.drawRightString(559, 804, invoice.invoice_no)
        canvas.drawRightString(559, 788, invoice.invoice_date.isoformat())
        canvas.setFont("Helvetica-Bold", 12)
        canvas.drawString(36, 765, invoice.supplier_name)
        canvas.setFont("Helvetica", 10)
        canvas.drawString(36, 747, f"Supplier GSTIN: {invoice.supplier_gstin}")
        canvas.line(36, 730, 559, 730)
        canvas.drawString(36, 710, f"Bill to: {buyer_name}")
        canvas.drawString(36, 692, f"Buyer GSTIN: {invoice.buyer_gstin}")
        canvas.drawString(36, 674, "Place of supply: Delhi (07)")
        return 646
    canvas.setFillColor(colors.HexColor("#183b45"))
    canvas.rect(36, 777, 523, 44, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 20)
    canvas.drawString(48, 791, "GST INVOICE")
    canvas.setFont("Helvetica", 11)
    canvas.drawRightString(547, 794, invoice.invoice_no)
    canvas.setFillColor(colors.black)
    for x, heading, name, gstin in (
        (36, "FROM / SUPPLIER", invoice.supplier_name, invoice.supplier_gstin),
        (310, "BILL TO / BUYER", buyer_name, invoice.buyer_gstin),
    ):
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(x, 751, heading)
        canvas.setFont("Helvetica", 10)
        name_lines = simpleSplit(name, "Helvetica", 10, 245)
        for offset, text in enumerate(name_lines):
            canvas.drawString(x, 733 - offset * 12, text)
        canvas.drawString(x, 698, f"GSTIN: {gstin}")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(36, 672, f"Date: {invoice.invoice_date.isoformat()}")
    canvas.drawRightString(559, 672, "Place of supply: Delhi (07)")
    return 646


def draw_items(canvas: Canvas, invoice: GeneratedInvoice, top: int) -> int:
    columns = [36, 256, 304, 339, 414, 494, 559]
    headings = ["Description", "HSN", "Qty", "Unit price", "Taxable", "GST %"]
    canvas.setFillColor(colors.HexColor("#e8eef0"))
    canvas.rect(36, top - 24, 523, 24, fill=1, stroke=0)
    canvas.setFillColor(colors.black)
    canvas.setFont("Helvetica-Bold", 9)
    for index, heading in enumerate(headings):
        canvas.drawString(columns[index] + 5, top - 16, heading)
    y = top - 24
    for line in invoice.line_items:
        description = simpleSplit(line.description, "Helvetica", 8, 210)
        height = max(34, len(description) * 10 + 14)
        if invoice.layout == "A":
            for x in columns:
                canvas.line(x, y, x, y - height)
        canvas.setFont("Helvetica", 8)
        for offset, text in enumerate(description):
            canvas.drawString(41, y - 15 - offset * 10, text)
        values = [
            line.hsn,
            str(line.qty),
            f"{line.unit_price:.2f}",
            f"{line.taxable_value:.2f}",
            str(line.gst_rate),
        ]
        for index, text in enumerate(values, start=1):
            canvas.drawRightString(columns[index + 1] - 5, y - 15, text)
        y -= height
        canvas.setStrokeColor(colors.HexColor("#a6b5ba"))
        canvas.line(36, y, 559, y)
    return y


def render_pdf(path: Path, invoice: GeneratedInvoice, buyer_name: str) -> None:
    canvas = Canvas(str(path), pagesize=A4, invariant=1, pageCompression=1)
    canvas.setTitle(f"Tax invoice {invoice.invoice_no}")
    canvas.setAuthor(invoice.supplier_name)
    y = draw_items(canvas, invoice, draw_header(canvas, invoice, buyer_name)) - 30
    if invoice.layout == "B":
        canvas.setFillColor(colors.HexColor("#eef3f4"))
        canvas.rect(320, y - 106, 239, 125, fill=1, stroke=0)
        canvas.setFillColor(colors.black)
    totals = [
        ("Taxable total", invoice.taxable_total),
        ("CGST", invoice.cgst),
        ("SGST", invoice.sgst),
        ("IGST", invoice.igst),
        ("Grand total (INR)", invoice.grand_total),
    ]
    for label, amount in totals:
        canvas.setFont("Helvetica-Bold" if label.startswith("Grand") else "Helvetica", 10)
        canvas.drawString(332, y, label)
        canvas.drawRightString(547, y, f"{amount:.2f}")
        y -= 22
    canvas.setFont("Helvetica", 8)
    canvas.drawString(36, 45, "Amounts in INR | Synthetic invoice for demonstration")
    canvas.save()


def generate(output_dir: Path = DATA_DIR) -> None:
    rng = random.Random(42)
    fake = Faker("en_IN")
    fake.seed_instance(42)
    suppliers = make_suppliers(fake)
    buyer_name = f"{fake.last_name()} Kirana Store"
    buyer_gstin = make_gstin("07", fake.bothify("?????####?", letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    invoices = [
        make_invoice(index, suppliers[index % len(suppliers)], buyer_gstin, rng)
        for index in range(20)
    ]
    for invoice in invoices:
        InvoiceData.model_validate(invoice.model_dump())
    invoice_dir = output_dir / "invoices"
    sample_dir = output_dir / "samples"
    invoice_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    for invoice in invoices:
        render_pdf(invoice_dir / invoice.file_name, invoice, buyer_name)
    (output_dir / "invoices_truth.jsonl").write_text(
        "".join(invoice.model_dump_json() + "\n" for invoice in invoices),
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "suppliers.json").write_text(
        TypeAdapter(list[Supplier]).dump_json(suppliers, indent=2).decode("utf-8") + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for number in (1001, 1004, 1009):
        name = f"INV-{number}.pdf"
        shutil.copyfile(invoice_dir / name, sample_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic GST invoices")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    generate(args.output_dir)


if __name__ == "__main__":
    main()
