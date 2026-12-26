import logging
import re
from typing import Literal

from openai import APIError, APIStatusError
from pydantic import ValidationError

from kirana import llm
from kirana.agents import fallback_router
from kirana.budget import RequestBudget
from kirana.config import get_settings
from kirana.domain.models import Route
from kirana.graph.prompts import SUPERVISOR_PROMPT
from kirana.graph.state import KiranaState, latest_user_text

logger = logging.getLogger(__name__)
_RECON_REQUEST = re.compile(
    r"\b(reconcile|reconciliation|match|matching|ledger|check|hisaab|milao)\b", re.I
)
_QA_REQUEST = re.compile(
    r"\b(rates?|hsn|legal|fraud|cheating|defective|nakli|dhokha)\b|"
    r"\b(?:what|how\s+much)\b[^.?!;]*\b(?:gst|tax)\b|"
    r"\b(?:gst|tax)\s+(?:on|for|kitna|kitni|question)\b",
    re.I,
)
_EXTRACT_REQUEST = re.compile(r"\b(extract|read|padh|padho)\b", re.I)
_MESSAGE_REQUEST = re.compile(
    r"\b(message|whatsapp|draft|send|bhejo)\b|\bsupplier\s+ko\s+(?:batao|bata\s+do)\b", re.I
)
_NO_MESSAGE = re.compile(
    r"\b(?:do\s+not|don't|dont|never)\s+(?:\w+\s+){0,3}"
    r"(?:message|send|draft|contact|notify)\b|"
    r"\b(?:mat|nahi|nahin)\s+(?:bhejo|bhejna|batao|message|send)\b|"
    r"\b(?:message|bhejna)\s+(?:nahi|nahin|mat)\b",
    re.I,
)
_HINGLISH = re.compile(
    r"\b(karo|kar|karna|kitna|kitni|hai|hain|batao|bhejo|padh|padho|jo|ka|ki|ke|"
    r"aur|nahi|nahin|galat|gadbad|lagta|lagti|teeno|inme|inko|kal|kya)\b",
    re.IGNORECASE,
)


def detect_language(message: str) -> Literal["en", "hinglish"]:
    return "hinglish" if _HINGLISH.search(message) else "en"


def summarize_state(state: KiranaState) -> str:
    report = state.get("recon_report")
    pending = state.get("pending_action")
    history = state.get("route_history", [])
    return "; ".join(
        [
            f"files={len(state.get('uploaded_files', []))}",
            f"extracted={len(state.get('invoices', []))}",
            f"extraction_errors={len(state.get('extraction_errors', []))}",
            f"recon_done={str(report is not None).lower()}",
            f"issues={len(report.issues) if report is not None else 0}",
            f"qa_done={str(state.get('qa_result') is not None).lower()}",
            f"pending_action={pending.kind if pending is not None else 'none'}",
            f"action_done={str(state.get('action_result') is not None).lower()}",
            f"last_route={history[-1].next if history else 'none'}",
            f"completed_this_turn={','.join(sorted(_completed_work(state))) or 'none'}",
            f"steps={state.get('step_count', 0)}",
        ]
    )


def _completed_work(state: KiranaState) -> set[str]:
    history = {route.next for route in state.get("route_history", [])}
    attempted = len(state.get("invoices", [])) + len(state.get("extraction_errors", []))
    completed = {
        "extractor": attempted >= len(state.get("uploaded_files", [])),
        "reconciler": state.get("recon_report") is not None,
        "gst_qa": state.get("qa_result") is not None,
        "comms": state.get("pending_action") is not None or state.get("action_result") is not None,
    }
    return {worker for worker, done in completed.items() if done and worker in history}


def _remaining_work(state: KiranaState, completed: set[str]) -> Route:
    text = latest_user_text(state)
    message_requested = bool(_MESSAGE_REQUEST.search(text) and not _NO_MESSAGE.search(text))
    if (_RECON_REQUEST.search(text) or message_requested) and "reconciler" not in completed:
        return Route(next="reconciler", reason="Override: complete requested ledger check")
    if _QA_REQUEST.search(text) and "gst_qa" not in completed:
        return Route(next="gst_qa", reason="Override: answer remaining GST question")
    if _EXTRACT_REQUEST.search(text) and "extractor" not in completed:
        return Route(next="extractor", reason="Override: read requested invoices")
    if message_requested and "comms" not in completed:
        return Route(next="comms", reason="Override: draft requested supplier message")
    return Route(next="FINISH", reason="Override: requested work already completed")


def enforce_rules(proposed: Route, state: KiranaState) -> Route:
    if proposed.out_of_scope:
        return Route(next="FINISH", reason="Override: request is out of scope", out_of_scope=True)
    completed = _completed_work(state)
    text = latest_user_text(state)
    if (
        proposed.next in completed
        or (proposed.next == "comms" and _NO_MESSAGE.search(text))
        or (
            proposed.next == "gst_qa" and "reconciler" in completed and not _QA_REQUEST.search(text)
        )
    ):
        proposed = _remaining_work(state, completed)
    if proposed.next == "gst_qa":
        return proposed
    files = state.get("uploaded_files", [])
    invoices = state.get("invoices", [])
    attempted = len(invoices) + len(state.get("extraction_errors", []))
    if proposed.next in {"reconciler", "comms"} and len(files) > attempted:
        return Route(next="extractor", reason="Override: uploaded files must be extracted first")
    if proposed.next == "reconciler" and not invoices:
        return Route(next="FINISH", reason="Override: no validated invoices for reconciliation")
    report = state.get("recon_report")
    if proposed.next == "comms" and (report is None or not report.issues):
        return Route(next="FINISH", reason="Override: comms requires reconciliation issues")
    if proposed.next == "extractor" and not files:
        return Route(next="FINISH", reason="Override: no uploaded files to extract")
    return proposed


def _fallback(state: KiranaState, error: Exception, reason: str) -> Route:
    # Keep traceback frames without exposing provider responses or validation inputs.
    safe_error = RuntimeError(reason)
    logger.warning(
        "Supervisor fallback: %s",
        reason,
        extra={
            "node": "supervisor",
            "thread_id": state.get("thread_id"),
            "error_type": type(error).__name__,
        },
        exc_info=(type(error), safe_error, error.__traceback__),
    )
    return enforce_rules(fallback_router.route(state), state)


async def decide(state: KiranaState, budget: RequestBudget) -> Route:
    text = latest_user_text(state)
    state["lang"] = detect_language(text)
    if not text.strip():
        return Route(next="FINISH", reason="No user message to route")
    messages = [
        llm.Message(role="system", content=SUPERVISOR_PROMPT),
        llm.Message(
            role="user",
            content=f"State summary: {summarize_state(state)}\nLatest user message:\n{text}",
        ),
    ]
    for attempt in range(2):
        try:
            proposed, _ = await llm.chat_json(
                messages, Route, get_settings().router_model, budget=budget
            )
        except ValidationError as error:
            if attempt == 0:
                messages.append(
                    llm.Message(
                        role="user",
                        content="Correct the route JSON. Exact validation errors: "
                        + error.json(include_url=False),
                    )
                )
                continue
            return _fallback(state, error, "route validation failed after retry")
        except APIError as error:
            if isinstance(error, APIStatusError) and error.status_code == 429:
                raise llm.LLMRateLimitError("Provider rate limit reached; try later") from None
            return _fallback(state, error, "provider API request failed")
        except llm.LLMResponseError as error:
            return _fallback(state, error, "provider response was unusable")
        return enforce_rules(proposed, state)
    raise RuntimeError("Supervisor validation retry bound was not enforced")
