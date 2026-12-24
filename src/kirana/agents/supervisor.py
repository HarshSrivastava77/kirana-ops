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
            f"steps={state.get('step_count', 0)}",
        ]
    )


def enforce_rules(proposed: Route, state: KiranaState) -> Route:
    if proposed.out_of_scope:
        return Route(next="FINISH", reason="Override: request is out of scope", out_of_scope=True)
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
            return enforce_rules(fallback_router.route(state), state)
        except APIError as error:
            if isinstance(error, APIStatusError) and error.status_code == 429:
                raise llm.LLMRateLimitError("Provider rate limit reached; try later") from None
            return enforce_rules(fallback_router.route(state), state)
        except llm.LLMResponseError:
            return enforce_rules(fallback_router.route(state), state)
        return enforce_rules(proposed, state)
    raise RuntimeError("Supervisor validation retry bound was not enforced")
