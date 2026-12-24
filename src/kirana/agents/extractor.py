import asyncio
import re
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from kirana import llm
from kirana.budget import RequestBudget
from kirana.config import get_settings
from kirana.domain.gstin import STATE_CODES
from kirana.domain.models import InvoiceData
from kirana.graph.prompts import EXTRACTOR_PROMPT
from kirana.ingest.pdf_text import NoTextLayerError, extract_text


class ExtractionResult(BaseModel):
    invoice: InvoiceData | None
    retries_used: int = Field(ge=0)
    usage: llm.Usage
    error: str | None


def _supported_by_text(invoice: InvoiceData, text: str) -> bool:
    normalized = " ".join(text.casefold().split())
    values = [
        invoice.invoice_no,
        invoice.supplier_name,
        invoice.supplier_gstin,
        invoice.buyer_gstin,
        *(line.description for line in invoice.line_items),
        *(line.hsn for line in invoice.line_items),
    ]
    if any(" ".join(value.casefold().split()) not in normalized for value in values):
        return False
    formats = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y")
    if not any(invoice.invoice_date.strftime(fmt).casefold() in normalized for fmt in formats):
        return False
    code = invoice.place_of_supply_state_code
    if (
        not re.search(rf"\b{re.escape(code)}\b", text)
        and STATE_CODES[code].casefold() not in normalized
    ):
        return False
    numbers = {
        Decimal(value.replace(",", ""))
        for value in re.findall(r"(?<![\w.])[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?![\w.])", text)
    }
    amounts = [
        invoice.taxable_total,
        invoice.cgst,
        invoice.sgst,
        invoice.igst,
        invoice.grand_total,
        *(
            value
            for line in invoice.line_items
            for value in (line.qty, line.unit_price, line.taxable_value, line.gst_rate)
        ),
    ]
    return all(amount in numbers for amount in amounts)


async def extract_invoice(path: Path, budget: RequestBudget) -> ExtractionResult:
    settings = get_settings()
    first_usage = len(budget.usages)

    def result(invoice: InvoiceData | None, retries: int, error: str | None) -> ExtractionResult:
        usages = budget.usages[first_usage:]
        return ExtractionResult(
            invoice=invoice,
            retries_used=retries,
            error=error,
            usage=llm.Usage(
                prompt_tokens=sum(usage.prompt_tokens for usage in usages),
                completion_tokens=sum(usage.completion_tokens for usage in usages),
                model=settings.llm_model,
            ),
        )

    try:
        text = await asyncio.to_thread(extract_text, path)
    except NoTextLayerError:
        return result(None, 0, "No usable PDF text layer; scanned images are v2")
    messages = [
        llm.Message(role="system", content=EXTRACTOR_PROMPT),
        llm.Message(role="user", content=text),
    ]
    for retry in range(settings.max_retries_extract + 1):
        try:
            invoice, _ = await llm.chat_json(
                messages, InvoiceData, settings.llm_model, budget=budget
            )
        except ValidationError as error:
            if retry == settings.max_retries_extract:
                return result(None, retry, "Invoice extraction failed validation")
            messages.append(
                llm.Message(
                    role="user",
                    content="Correct the JSON using only the source text. Exact validation errors: "
                    + error.json(include_url=False),
                )
            )
            continue
        if not _supported_by_text(invoice, text):
            return result(None, retry, "Required invoice values are absent from the PDF text")
        return result(invoice, retry, None)
    raise RuntimeError("Extraction retry bound was not enforced")
