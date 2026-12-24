import json
from collections.abc import Iterator
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from pydantic import SecretStr

from kirana import llm
from kirana.agents import gst_qa
from kirana.budget import RequestBudget
from kirana.config import Settings
from kirana.domain.rates import search_rates

URL = "https://nyaya.example.test/ask"


@pytest.fixture(autouse=True)
def http() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as router:
        yield router


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(
        _env_file=None,
        nyaya_api_url=URL.removesuffix("/ask"),
        nyaya_api_key="test-proxy-key",
        nyaya_timeout_seconds=3,
    )
    monkeypatch.setattr(gst_qa, "get_settings", lambda: settings)
    monkeypatch.setattr(gst_qa, "sleep", AsyncMock())
    return settings


@pytest.fixture(autouse=True)
def no_llm(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mocked = AsyncMock(side_effect=AssertionError("No LLM call expected"))
    monkeypatch.setattr(llm, "chat", mocked)
    return mocked


def budget() -> RequestBudget:
    return RequestBudget(token_budget=1000, deadline_s=30, min_interval_s=0)


def legal_response() -> dict[str, object]:
    return {
        "answer": "Please review the cited source.",
        "citations": [{"act": "Example Act", "section_no": "1"}],
        "route": "legal_question",
        "grounded": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question,lang",
    [
        ("What GST rate applies to biscuits?", "en"),
        ("biscuit pe GST kitna lagta hai?", "hinglish"),
        ("GST on HSN 19059000?", "en"),
    ],
)
async def test_local_rate_answer_and_citation(
    question: str, lang: str, http: respx.MockRouter, no_llm: AsyncMock
) -> None:
    result = await gst_qa.answer(question, lang, budget())
    rate = search_rates("biscuits")[0]
    assert result.used == "local_rates"
    assert f"{rate.rate}%" in result.answer
    assert rate.description in result.answer
    assert any("data/gst_rates.csv (CBIC, checked 2026-12-22)" == s for s in result.sources)
    if lang == "hinglish":
        assert "hai" in result.answer
    no_llm.assert_not_awaited()
    assert not http.calls


@pytest.mark.asyncio
async def test_multiword_item_is_not_confused_with_other_powders() -> None:
    result = await gst_qa.answer("What GST applies to detergent powder?", "en", budget())
    assert result.used == "local_rates"
    assert "18%" in result.answer
    assert "Detergent powder" in result.answer


@pytest.mark.asyncio
async def test_unknown_rate_does_not_invent_a_slab(http: respx.MockRouter) -> None:
    result = await gst_qa.answer("GST for HSN 9999?", "en", budget())
    assert result.used == "unavailable" and result.sources == []
    assert "%" not in result.answer
    assert not http.calls


@pytest.mark.asyncio
async def test_out_of_scope_question_uses_fixed_response(http: respx.MockRouter) -> None:
    result = await gst_qa.answer("IPL score batao", "hinglish", budget())
    assert result.used == "out_of_scope" and result.sources == []
    assert "invoices" in result.answer and "GST" in result.answer
    assert not http.calls


@pytest.mark.asyncio
async def test_legal_api_contract_and_citations(http: respx.MockRouter) -> None:
    route = http.post(URL).respond(200, json=legal_response())
    question = "A supplier gave me a fake bill for rice. What can I do?"
    result = await gst_qa.answer(question, "en", budget())
    assert result.used == "nyaya"
    assert result.answer == legal_response()["answer"]
    assert result.sources == ["Example Act, Section 1"]
    request = route.calls[0].request
    assert json.loads(request.content) == {"question": question}
    assert request.headers["X-Nyaya-Proxy-Key"] == "test-proxy-key"
    assert request.extensions["timeout"]["read"] == 3


@pytest.mark.asyncio
async def test_optional_api_key_is_omitted(http: respx.MockRouter, configured: Settings) -> None:
    configured.nyaya_api_key = SecretStr("")
    route = http.post(URL).respond(200, json=legal_response())
    await gst_qa.answer("supplier sent defective goods", "en", budget())
    assert "X-Nyaya-Proxy-Key" not in route.calls[0].request.headers


@pytest.mark.asyncio
async def test_timeout_has_bounded_retries_and_safe_response(http: respx.MockRouter) -> None:
    route = http.post(URL).mock(side_effect=httpx.ReadTimeout("private question"))
    result = await gst_qa.answer("supplier cheated me", "en", budget())
    assert result.used == "unavailable" and result.sources == []
    assert "private question" not in result.answer
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_transient_http_failure_is_retried(http: respx.MockRouter) -> None:
    route = http.post(URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=legal_response())]
    )
    result = await gst_qa.answer("supplier sent a fake bill", "en", budget())
    assert result.used == "nyaya" and route.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 429])
async def test_not_found_and_rate_limit_are_not_retried(
    http: respx.MockRouter, status: int
) -> None:
    route = http.post(URL).respond(status)
    result = await gst_qa.answer("supplier sent a fake bill", "hinglish", budget())
    assert result.used == "unavailable" and result.sources == []
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_ungrounded_answer_is_not_trusted(http: respx.MockRouter) -> None:
    response = {**legal_response(), "grounded": False, "route": "out_of_scope"}
    http.post(URL).respond(200, json=response)
    result = await gst_qa.answer("supplier sent a fake bill", "en", budget())
    assert result.used == "unavailable" and result.answer != response["answer"]


@pytest.mark.asyncio
async def test_invalid_api_response_is_handled(http: respx.MockRouter) -> None:
    http.post(URL).respond(200, json={"answer": ["invalid"]})
    result = await gst_qa.answer("supplier sent a fake bill", "en", budget())
    assert result.used == "unavailable" and result.sources == []


@pytest.mark.asyncio
async def test_missing_api_url_is_handled(configured: Settings, http: respx.MockRouter) -> None:
    configured.nyaya_api_url = ""
    result = await gst_qa.answer("supplier sent a fake bill", "en", budget())
    assert result.used == "unavailable"
    assert not http.calls
