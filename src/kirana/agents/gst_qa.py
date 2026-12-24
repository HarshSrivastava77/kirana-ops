import asyncio
import re
from asyncio import sleep
from typing import Literal

import httpx
from pydantic import BaseModel, Field, StrictBool, ValidationError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from kirana.budget import DeadlineExceeded, RequestBudget
from kirana.config import get_settings
from kirana.domain.rates import GstRate, rate_for_hsn, search_rates

_LEGAL = re.compile(
    r"\b(fake|forged|fraud|cheat(?:ed|ing)?|defect(?:ive|s)?|consumer|complaint|"
    r"nakli|dhokha|kharab|shikayat|kanuni|kanooni)\b",
    re.IGNORECASE,
)
_RATE = re.compile(r"\b(gst|tax|rate|rates|hsn|kitna|kitni)\b", re.IGNORECASE)
_STOP_WORDS = set(
    "what is the gst tax rate rates for on of to in and a an does apply applies "
    "kitna kitni hai hain pe par ka ki ke lagta lagti batao bata please hsn "
    "much how per kya kg litre piece pack".split()
)
_ALIASES = {
    "biscuit": "biscuits",
    "notebook": "notebooks",
    "pen": "pens",
    "noodle": "noodles",
    "chawal": "rice",
    "doodh": "milk",
    "dudh": "milk",
    "cheeni": "sugar",
    "namak": "salt",
    "sabun": "soap",
    "tel": "oil",
}


class QAResult(BaseModel):
    answer: str = Field(min_length=1)
    sources: list[str]
    used: Literal["local_rates", "nyaya", "unavailable", "out_of_scope"]


class _NyayaRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class _Citation(BaseModel):
    act: str = Field(min_length=1)
    section_no: str = Field(min_length=1)


class _NyayaResponse(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[_Citation] = Field(default_factory=list)
    grounded: StrictBool = False
    route: Literal[
        "baseline",
        "hybrid",
        "legal_question",
        "section_lookup",
        "out_of_scope",
        "budget_exhausted",
    ]


def _find_rates(question: str) -> list[GstRate]:
    found: list[GstRate] = []
    for hsn in re.findall(r"\b[0-9]{4,8}\b", question):
        rate = rate_for_hsn(hsn)
        if rate is not None:
            found.append(rate)
    if not found:
        for phrase in re.split(r"\b(?:and|aur)\b|[,;]", question.casefold()):
            words = [
                _ALIASES.get(word, word)
                for word in re.findall(r"[a-z0-9]+", phrase)
                if word not in _STOP_WORDS
            ]
            if words:
                found.extend(search_rates(" ".join(words)))
    unique = {(row.hsn, row.description): row for row in found}
    return list(unique.values())[:5]


def _rate_result(rates: list[GstRate], lang: str) -> QAResult:
    sources: list[str] = []
    lines: list[str] = []
    for rate in rates:
        checked = re.search(r"\bchecked\s+([0-9]{4}-[0-9]{2}-[0-9]{2})\b", rate.source)
        source = (
            f"data/gst_rates.csv (CBIC, checked {checked[1]})"
            if checked
            else f"data/gst_rates.csv ({rate.source})"
        )
        if source not in sources:
            sources.append(source)
        label = f"{rate.description} (HSN {rate.hsn})"
        lines.append(
            f"{label}: {rate.rate}% GST." if lang == "en" else f"{label} par GST {rate.rate}% hai."
        )
    return QAResult(
        answer="\n".join([*lines, "Source: " + "; ".join(sources)]),
        sources=sources,
        used="local_rates",
    )


def _unavailable(lang: str, *, not_found: bool = False) -> QAResult:
    if not_found:
        text = (
            "I could not find a supported answer in the legal service."
            if lang == "en"
            else "Legal service mein is sawal ka supported jawab nahi mila."
        )
    else:
        text = (
            "The legal service is unavailable or busy. Please try again later."
            if lang == "en"
            else "Legal service abhi available nahi hai. Thodi der baad try kijiye."
        )
    return QAResult(answer=text, sources=[], used="unavailable")


def _transient(error: BaseException) -> bool:
    return isinstance(error, httpx.TransportError) or (
        isinstance(error, httpx.HTTPStatusError) and 500 <= error.response.status_code < 600
    )


async def _legal_answer(question: str, lang: str, budget: RequestBudget) -> QAResult:
    settings = get_settings()
    if not settings.nyaya_api_url.strip():
        return _unavailable(lang)
    request = _NyayaRequest(question=question)
    headers = {}
    if settings.nyaya_api_key.get_secret_value():
        headers["X-Nyaya-Proxy-Key"] = settings.nyaya_api_key.get_secret_value()
    try:
        async with httpx.AsyncClient(timeout=settings.nyaya_timeout_seconds) as client:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(2),
                wait=wait_exponential(multiplier=0.25, min=0.25, max=1),
                retry=retry_if_exception(_transient),
                sleep=sleep,
                reraise=True,
            ):
                with attempt:
                    await budget.reserve()
                    try:
                        async with asyncio.timeout(budget.remaining_seconds):
                            response = await client.post(
                                settings.nyaya_api_url.rstrip("/") + "/ask",
                                json=request.model_dump(),
                                headers=headers,
                                timeout=min(
                                    settings.nyaya_timeout_seconds, budget.remaining_seconds
                                ),
                            )
                    except TimeoutError:
                        raise DeadlineExceeded("Request deadline exceeded") from None
                    response.raise_for_status()
                    payload = _NyayaResponse.model_validate_json(response.content)
                    supported = payload.grounded or payload.route == "baseline"
                    if (
                        not supported
                        or not payload.citations
                        or not payload.answer.strip()
                        or payload.route in {"out_of_scope", "budget_exhausted"}
                    ):
                        return _unavailable(lang, not_found=True)
                    return QAResult(
                        answer=payload.answer,
                        sources=[
                            f"{citation.act}, Section {citation.section_no}"
                            for citation in payload.citations
                        ],
                        used="nyaya",
                    )
    except httpx.HTTPStatusError as error:
        return _unavailable(lang, not_found=error.response.status_code == 404)
    except (httpx.HTTPError, ValidationError):
        return _unavailable(lang)
    return _unavailable(lang)


async def answer(question: str, lang: Literal["en", "hinglish"], budget: RequestBudget) -> QAResult:
    if lang not in {"en", "hinglish"}:
        raise ValueError("Unsupported language hint")
    question = question.strip()
    if _LEGAL.search(question):
        return await _legal_answer(question, lang, budget)
    rates = _find_rates(question)
    if rates:
        return _rate_result(rates, lang)
    if _RATE.search(question):
        return QAResult(
            answer=(
                "I could not find a matching item or HSN in the local GST rate table."
                if lang == "en"
                else "Local GST table mein yeh item ya HSN nahi mila."
            ),
            sources=[],
            used="unavailable",
        )
    return QAResult(
        answer=(
            "I can help with invoices, ledger checks, GST rates and supplier messages."
            if lang == "en"
            else "Main invoices, ledger checks, GST rates aur supplier messages "
            "mein madad kar sakta hoon."
        ),
        sources=[],
        used="out_of_scope",
    )
