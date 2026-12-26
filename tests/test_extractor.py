import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import APIStatusError, APITimeoutError, RateLimitError
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from kirana import budget as budget_module
from kirana import cost, llm
from kirana.agents import extractor
from kirana.budget import BudgetExceeded, DeadlineExceeded, RequestBudget
from kirana.config import Settings
from kirana.domain.models import InvoiceData
from kirana.ingest.pdf_text import NoTextLayerError, extract_text

DATA = Path(__file__).resolve().parents[1] / "data"
PDF = DATA / "invoices" / "INV-1001.pdf"
MODEL = "groq/test-model"


class Clock:
    def __init__(self) -> None:
        self.value = 100.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.value

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.value += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(budget_module, "monotonic", clock.now)
    monkeypatch.setattr(budget_module.asyncio, "sleep", clock.sleep)
    return clock


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(
        _env_file=None,
        app_env="test",
        groq_api_key="test-key",
        llm_model=MODEL,
        llm_max_attempts=2,
        max_retries_extract=2,
        llm_min_interval_seconds=0,
    )
    for module in (llm, cost, extractor):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    llm.get_client.cache_clear()
    return settings


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create = AsyncMock()
    monkeypatch.setattr(llm, "get_client", lambda provider: client)
    return client


@pytest.fixture
def invoice() -> InvoiceData:
    line = (DATA / "invoices_truth.jsonl").read_text(encoding="utf-8").splitlines()[0]
    return InvoiceData.model_validate_json(line)


def completion(content: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "test-completion",
            "object": "chat.completion",
            "created": 1,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    )


def status_error(code: int) -> APIStatusError:
    response = httpx.Response(code, request=httpx.Request("POST", "https://example.test"))
    error_type = RateLimitError if code == 429 else APIStatusError
    return error_type("provider error", response=response, body={})


def request_budget() -> RequestBudget:
    return RequestBudget(token_budget=1000, deadline_s=30, min_interval_s=0)


def test_shared_provider_client_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = MagicMock()
    monkeypatch.setattr(llm, "AsyncOpenAI", constructor)
    try:
        assert llm.get_client("groq") is llm.get_client("groq")
        constructor.assert_called_once()
        kwargs = constructor.call_args.kwargs
        assert kwargs["base_url"] == "https://api.groq.com/openai/v1"
        assert kwargs["max_retries"] == 0
        assert kwargs["timeout"] == 30
    finally:
        llm.get_client.cache_clear()


@pytest.mark.asyncio
async def test_chat_records_usage_and_strips_only_provider_prefix(client: MagicMock) -> None:
    client.chat.completions.create.return_value = completion("done")
    budget = request_budget()
    text, usage = await llm.chat(
        [llm.Message(role="user", content="test")], "groq/vendor/model", budget=budget
    )
    assert text == "done"
    assert usage.prompt_tokens == 10 and usage.completion_tokens == 5
    assert usage.model == "groq/vendor/model"
    assert budget.tokens_used == 15
    assert client.chat.completions.create.call_args.kwargs["model"] == "vendor/model"


@pytest.mark.asyncio
async def test_json_mode_validates_schema(client: MagicMock, invoice: InvoiceData) -> None:
    client.chat.completions.create.return_value = completion(invoice.model_dump_json())
    parsed, _ = await llm.chat_json(
        [llm.Message(role="user", content="test")],
        InvoiceData,
        MODEL,
        budget=request_budget(),
    )
    assert parsed == invoice
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"] == {"type": "json_object"}
    assert "supplier_gstin" in kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_invalid_json_is_charged_before_validation(client: MagicMock) -> None:
    client.chat.completions.create.return_value = completion("not JSON")
    budget = request_budget()
    with pytest.raises(ValidationError):
        await llm.chat_json([], InvoiceData, MODEL, budget=budget)
    assert budget.tokens_used == 15


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "server"])
async def test_only_transient_errors_are_retried(
    client: MagicMock, clock: Clock, failure: str
) -> None:
    error = (
        APITimeoutError(request=httpx.Request("POST", "https://example.test"))
        if failure == "timeout"
        else status_error(503)
    )
    client.chat.completions.create.side_effect = [error, completion("done")]
    assert (await llm.chat([], MODEL, budget=request_budget()))[0] == "done"
    assert client.chat.completions.create.await_count == 2
    assert clock.sleeps == [1.0]


@pytest.mark.asyncio
async def test_provider_retry_bound(client: MagicMock, clock: Clock) -> None:
    client.chat.completions.create.side_effect = status_error(500)
    with pytest.raises(APIStatusError):
        await llm.chat([], MODEL, budget=request_budget())
    assert client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [400, 401])
async def test_nontransient_errors_are_not_retried(client: MagicMock, code: int) -> None:
    client.chat.completions.create.side_effect = status_error(code)
    with pytest.raises(APIStatusError):
        await llm.chat([], MODEL, budget=request_budget())
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_extractor_happy_path(client: MagicMock, invoice: InvoiceData) -> None:
    client.chat.completions.create.return_value = completion(invoice.model_dump_json())
    result = await extractor.extract_invoice(PDF, request_budget())
    assert result.invoice == invoice
    assert result.error is None and result.retries_used == 0
    assert result.usage.prompt_tokens == 10 and result.usage.completion_tokens == 5


@pytest.mark.asyncio
async def test_extractor_retries_wrong_total(client: MagicMock, invoice: InvoiceData) -> None:
    wrong = invoice.model_dump(mode="json")
    wrong["grand_total"] = "99999.00"
    client.chat.completions.create.side_effect = [
        completion(json.dumps(wrong)),
        completion(invoice.model_dump_json()),
    ]
    result = await extractor.extract_invoice(PDF, request_budget())
    assert result.invoice == invoice and result.retries_used == 1
    assert result.usage.prompt_tokens == 20 and result.usage.completion_tokens == 10
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert "Grand total does not match" in messages[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ['{"invoice_no":"incomplete"}', "not JSON"])
async def test_extractor_stops_at_validation_retry_bound(
    client: MagicMock, configured: Settings, content: str
) -> None:
    client.chat.completions.create.return_value = completion(content)
    result = await extractor.extract_invoice(PDF, request_budget())
    assert result.invoice is None and result.error
    assert result.retries_used == configured.max_retries_extract
    assert client.chat.completions.create.await_count == configured.max_retries_extract + 1
    assert result.usage.prompt_tokens == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["chat", "extractor"])
@pytest.mark.parametrize(
    "limit_message", ["Requests per minute exceeded", "Tokens per day exceeded"]
)
async def test_rate_limit_propagates_without_retry(
    client: MagicMock,
    target: str,
    limit_message: str,
) -> None:
    error = status_error(429)
    error.body = {"error": {"code": "rate_limit_exceeded", "message": limit_message}}
    client.chat.completions.create.side_effect = error
    with pytest.raises(llm.LLMRateLimitError):
        if target == "chat":
            await llm.chat([], MODEL, budget=request_budget())
        else:
            await extractor.extract_invoice(PDF, request_budget())
    assert client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_absent_text_layer_avoids_llm(
    client: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_text(path: Path) -> str:
        raise NoTextLayerError("No usable text layer; scanned images are v2")

    monkeypatch.setattr(extractor, "extract_text", no_text)
    result = await extractor.extract_invoice(PDF, request_budget())
    assert result.invoice is None and result.error
    assert result.usage.prompt_tokens == 0
    client.chat.completions.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_source_value_is_not_invented(
    client: MagicMock, invoice: InvoiceData, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = extract_text(PDF).replace(invoice.buyer_gstin, "")
    monkeypatch.setattr(extractor, "extract_text", lambda path: text)
    client.chat.completions.create.return_value = completion(invoice.model_dump_json())
    result = await extractor.extract_invoice(PDF, request_budget())
    assert result.invoice is None and result.error
    assert invoice.buyer_gstin not in result.error


@pytest.mark.asyncio
async def test_budget_records_pacing_separately(clock: Clock) -> None:
    budget = RequestBudget(token_budget=100, deadline_s=20, min_interval_s=2)
    await budget.reserve()
    clock.value += 0.5
    await budget.reserve()
    assert clock.sleeps == [1.5]
    assert budget.throttle_seconds == 1.5


@pytest.mark.asyncio
async def test_budget_blocks_exhausted_tokens(clock: Clock) -> None:
    budget = RequestBudget(token_budget=15, deadline_s=20, min_interval_s=0)
    budget.charge(llm.Usage(prompt_tokens=10, completion_tokens=5, model=MODEL))
    with pytest.raises(BudgetExceeded):
        await budget.reserve()


def test_budget_records_usage_even_when_charge_exceeds_limit(clock: Clock) -> None:
    budget = RequestBudget(token_budget=10, deadline_s=20, min_interval_s=0)
    with pytest.raises(BudgetExceeded):
        budget.charge(llm.Usage(prompt_tokens=10, completion_tokens=5, model=MODEL))
    assert budget.tokens_used == 15 and len(budget.usages) == 1


@pytest.mark.asyncio
async def test_pacing_cannot_cross_deadline(clock: Clock) -> None:
    budget = RequestBudget(token_budget=100, deadline_s=1, min_interval_s=2)
    await budget.reserve()
    with pytest.raises(DeadlineExceeded):
        await budget.reserve()
    assert clock.sleeps == []


@pytest.mark.asyncio
async def test_expired_deadline_prevents_provider_call(client: MagicMock, clock: Clock) -> None:
    budget = request_budget()
    clock.value += 31
    with pytest.raises(DeadlineExceeded):
        await llm.chat([], MODEL, budget=budget)
    client.chat.completions.create.assert_not_awaited()


def test_cost_defaults_to_free_tier() -> None:
    assert cost.cost_inr(llm.Usage(prompt_tokens=100, completion_tokens=20, model=MODEL)) == 0


def test_configured_decimal_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None, llm_prices_inr_per_million={MODEL: {"input": "10", "output": "20"}}
    )
    monkeypatch.setattr(cost, "get_settings", lambda: settings)
    usage = llm.Usage(prompt_tokens=100000, completion_tokens=50000, model=MODEL)
    assert cost.cost_inr(usage) == Decimal("2.00")


def test_price_table_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "LLM_PRICES_INR_PER_MILLION", json.dumps({MODEL: {"input": "1.25", "output": "2.50"}})
    )
    settings = Settings(_env_file=None)
    assert settings.llm_prices_inr_per_million[MODEL].input == Decimal("1.25")
