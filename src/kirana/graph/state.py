from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, convert_to_messages
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict

from kirana.agents.gst_qa import QAResult
from kirana.domain.models import InvoiceData, PendingAction, ReconReport, Route


class Event(BaseModel):
    type: Literal["route", "agent", "interrupt", "final", "error"]
    node: str
    summary: str
    reason: str | None = None


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "edit", "reject"]
    body: str | None = None


class KiranaState(TypedDict, total=False):
    thread_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    lang: Literal["en", "hinglish"]
    uploaded_files: list[str]
    invoices: list[InvoiceData]
    extraction_errors: list[str]
    recon_report: ReconReport | None
    recon_explanation: str | None
    qa_result: QAResult | None
    pending_action: PendingAction | None
    action_result: str | None
    step_count: int
    route_history: list[Route]
    finished_reason: str | None
    approval_resumed: bool
    approval_error: str | None


def latest_user_text(state: KiranaState) -> str:
    for message in reversed(convert_to_messages(state.get("messages", []))):
        if message.type != "human":
            continue
        if isinstance(message.content, str):
            return message.content
        parts: list[str] = []
        for block in message.content:
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""
