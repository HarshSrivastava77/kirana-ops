import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError
from sqlalchemy.orm import Session

from kirana import llm
from kirana.agents import comms, extractor, gst_qa, reconciler, supervisor
from kirana.agents.extractor import ExtractionResult
from kirana.agents.gst_qa import QAResult
from kirana.budget import BudgetExceeded, DeadlineExceeded, RequestBudget
from kirana.config import Settings
from kirana.db import repo
from kirana.db.repo import SupplierData
from kirana.domain.models import PendingAction, ReconIssue, ReconReport, Route
from kirana.graph.actions import execute_action
from kirana.graph.state import ApprovalDecision, Event, KiranaState, latest_user_text

logger = logging.getLogger(__name__)
Language = Literal["en", "hinglish"]


@dataclass
class RunContext:
    budget: RequestBudget
    thread_id: str
    events: list[Event] = field(default_factory=list)


@dataclass
class GraphDeps:
    settings: Settings
    checkpointer: BaseCheckpointSaver
    session_factory: Callable[[], Session]
    decide: Callable[[KiranaState, RequestBudget], Awaitable[Route]] = field(
        default_factory=lambda: supervisor.decide
    )
    extract: Callable[[Path, RequestBudget], Awaitable[ExtractionResult]] = field(
        default_factory=lambda: extractor.extract_invoice
    )
    reconcile: Callable[..., Awaitable[tuple[ReconReport, str]]] = field(
        default_factory=lambda: reconciler.reconcile
    )
    answer: Callable[[str, Language, RequestBudget], Awaitable[QAResult]] = field(
        default_factory=lambda: gst_qa.answer
    )
    draft: Callable[
        [ReconIssue, SupplierData, Language, RequestBudget], Awaitable[PendingAction]
    ] = field(default_factory=lambda: comms.draft)
    supplier: Callable[[str], SupplierData | None] = field(
        default_factory=lambda: repo.get_supplier_by_gstin
    )


def _final_text(state: KiranaState) -> str:
    hinglish = state.get("lang", "en") == "hinglish"
    reason = state.get("finished_reason")
    if reason in {"budget", "step_limit"}:
        results: list[str] = []
        qa = state.get("qa_result")
        if qa is not None:
            sources = "\nSources: " + "; ".join(qa.sources) if qa.sources else ""
            results.append(qa.answer + sources)
        report = state.get("recon_report")
        if report is not None:
            explanation = state.get("recon_explanation")
            if explanation:
                results.append(explanation)
            else:
                results.append(
                    f"Ledger check: {report.checked_count} checked, "
                    f"{report.matched_count} matched, "
                    f"{len(report.issues)} issues."
                    if not hinglish
                    else f"Ledger check: {report.checked_count} check hue, "
                    f"{report.matched_count} match hue, {len(report.issues)} gadbad."
                )
                results.extend(f"{issue.invoice_no}: {issue.details}" for issue in report.issues)
        if reason == "budget":
            note = (
                "Request ka budget ya time limit aa gaya."
                if hinglish
                else "Request budget or deadline reached."
            )
        else:
            note = "Step limit aa gaya." if hinglish else "Step limit reached."
        if results:
            note += (
                " Baaki kaam adhura ho sakta hai."
                if hinglish
                else " Remaining work may be incomplete."
            )
        else:
            note += " Chhota request try kijiye." if hinglish else " Please try a smaller request."
        return "\n\n".join([*results, note])
    if reason == "out_of_scope":
        return (
            "Main invoices, ledger checks, GST rates aur supplier messages "
            "mein madad kar sakta hoon."
            if hinglish
            else "I can help with invoices, ledger checks, GST rates and supplier messages."
        )
    if reason == "error":
        return (
            "Yeh request poori nahi hui. Dobara try kijiye."
            if hinglish
            else "I could not complete this request. Please try again."
        )
    if state.get("action_result") == "queued":
        return (
            "Approved supplier message demo outbox mein queue ho gaya."
            if hinglish
            else "Approved supplier message queued in the demo outbox."
        )
    if state.get("action_result") == "rejected":
        return (
            "Draft reject ho gaya; koi message queue nahi hua."
            if hinglish
            else "Draft rejected; no message was queued."
        )
    qa = state.get("qa_result")
    if qa is not None:
        sources = "\nSources: " + "; ".join(qa.sources) if qa.sources else ""
        return qa.answer + sources
    if state.get("recon_explanation"):
        return state["recon_explanation"] or ""
    count = len(state.get("invoices", []))
    if count:
        return f"{count} invoices extract ho gaye." if hinglish else f"Extracted {count} invoices."
    return "Koi aur kaam nahi hai." if hinglish else "No further work was completed."


def build_graph(deps: GraphDeps) -> CompiledStateGraph:
    builder = StateGraph(KiranaState, context_schema=RunContext)

    async def supervisor_node(
        state: KiranaState, runtime: Runtime[RunContext]
    ) -> dict[str, object]:
        proposal = await deps.decide(state, runtime.context.budget)
        route = supervisor.enforce_rules(proposal, state)
        runtime.context.events.append(
            Event(
                type="route",
                node="supervisor",
                summary=f"Selected {route.next}",
                reason=route.reason,
            )
        )
        return {
            "lang": supervisor.detect_language(latest_user_text(state)),
            "route_history": [*state.get("route_history", []), route],
            "finished_reason": "out_of_scope" if route.out_of_scope else None,
        }

    async def extractor_node(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
        invoices = list(state.get("invoices", []))
        errors = list(state.get("extraction_errors", []))
        attempted = len(invoices) + len(errors)
        for path in state.get("uploaded_files", [])[attempted:]:
            result = await deps.extract(Path(path), runtime.context.budget)
            if result.invoice is not None and result.error is None:
                invoices.append(result.invoice)
            else:
                errors.append("Invoice extraction failed")
        return {"invoices": invoices, "extraction_errors": errors}

    async def reconciler_node(
        state: KiranaState, runtime: Runtime[RunContext]
    ) -> dict[str, object]:
        report, explanation = await deps.reconcile(
            state.get("invoices", []), runtime.context.budget, lang=state.get("lang", "en")
        )
        return {"recon_report": report, "recon_explanation": explanation}

    async def qa_node(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
        result = await deps.answer(
            latest_user_text(state), state.get("lang", "en"), runtime.context.budget
        )
        return {"qa_result": result}

    async def comms_node(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
        report = state.get("recon_report")
        if report is None or not report.issues:
            raise ValueError("A reconciliation issue is required")
        issue = report.issues[0]
        supplier = deps.supplier(issue.supplier_gstin)
        if supplier is None:
            raise ValueError("Supplier could not be found")
        pending = await deps.draft(issue, supplier, state.get("lang", "en"), runtime.context.budget)
        return {
            "pending_action": pending.model_copy(update={"approved": False, "edited": False}),
            "approval_resumed": False,
            "approval_error": None,
            "action_result": None,
        }

    async def approval_node(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
        pending = state.get("pending_action")
        if pending is None:
            raise ValueError("No pending action to approve")
        try:
            value = interrupt(
                {
                    "pending_action": pending.model_dump(mode="json"),
                    "error": state.get("approval_error"),
                }
            )
        except GraphInterrupt:
            runtime.context.events.append(
                Event(
                    type="interrupt",
                    node="approval_gate",
                    summary="Awaiting owner approval",
                    reason=state.get("approval_error"),
                )
            )
            raise
        try:
            decision = ApprovalDecision.model_validate(value)
        except ValidationError:
            return {"approval_error": "Choose approve, edit or reject", "approval_resumed": False}
        if decision.decision == "reject":
            return {
                "pending_action": None,
                "action_result": "rejected",
                "approval_resumed": False,
                "approval_error": None,
            }
        updates: dict[str, object] = {"approved": True}
        if decision.decision == "edit":
            body = decision.body
            if (
                body is None
                or not body.strip()
                or len(body) > 400
                or not re.search(rf"(?<![\w-]){re.escape(pending.invoice_no)}(?![\w-])", body)
            ):
                return {
                    "approval_error": (
                        "Edit must be at most 400 characters and keep the invoice number"
                    ),
                    "approval_resumed": False,
                }
            updates.update(body=body, edited=True)
        return {
            "pending_action": pending.model_copy(update=updates),
            "approval_resumed": True,
            "approval_error": None,
        }

    async def execute_node(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
        with deps.session_factory() as session, session.begin():
            result = execute_action(state, session)
        return {
            "action_result": result,
            "pending_action": None,
            "approval_resumed": False,
            "approval_error": None,
        }

    def guarded(
        name: str, work: Callable[..., Awaitable[dict[str, object]]]
    ) -> Callable[..., Awaitable[dict[str, object]]]:
        async def node(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
            step = state.get("step_count", 0)
            if step >= deps.settings.max_steps:
                return {"finished_reason": "step_limit"}
            try:
                if runtime.context.budget.remaining_seconds <= 0:
                    raise DeadlineExceeded("Request deadline exceeded")
                updates = await work(state, runtime)
            except (GraphInterrupt, llm.LLMRateLimitError):
                raise
            except (BudgetExceeded, DeadlineExceeded):
                runtime.context.events.append(
                    Event(type="error", node=name, summary="Request budget or deadline reached")
                )
                updates = {"finished_reason": "budget"}
            except Exception as error:
                logger.exception(
                    "Graph node failed",
                    extra={
                        "thread_id": runtime.context.thread_id,
                        "node": name,
                        "error_type": type(error).__name__,
                    },
                )
                runtime.context.events.append(
                    Event(type="error", node=name, summary="Request could not be completed")
                )
                updates = {"finished_reason": "error"}
            if name != "supervisor":
                runtime.context.events.append(
                    Event(type="agent", node=name, summary="Step completed")
                )
            if step + 1 >= deps.settings.max_steps and not updates.get("finished_reason"):
                updates = {**updates, "finished_reason": "step_limit"}
            return {**updates, "step_count": step + 1}

        return node

    async def finalize(state: KiranaState, runtime: Runtime[RunContext]) -> dict[str, object]:
        reason = state.get("finished_reason") or "completed"
        final_state = {**state, "finished_reason": reason}
        text = _final_text(final_state)
        runtime.context.events.append(
            Event(type="final", node="finalize", summary="Turn finished", reason=reason)
        )
        return {
            "messages": [AIMessage(content=text)],
            "finished_reason": reason,
            "pending_action": None,
            "approval_resumed": False,
            "approval_error": None,
            "step_count": state.get("step_count", 0) + 1,
        }

    def guarded_target(state: KiranaState, target: str) -> str:
        if state.get("finished_reason") is not None:
            return "finalize"
        if state.get("step_count", 0) >= deps.settings.max_steps:
            return "finalize"
        return target

    def after_supervisor(state: KiranaState) -> str:
        history = state.get("route_history", [])
        target = history[-1].next if history else "FINISH"
        return guarded_target(state, "finalize" if target == "FINISH" else target)

    def after_approval(state: KiranaState) -> str:
        pending = state.get("pending_action")
        if pending is None:
            target = "supervisor"
        elif pending.approved is True and state.get("approval_resumed") is True:
            target = "execute_action"
        else:
            target = "approval_gate"
        return guarded_target(state, target)

    work = {
        "supervisor": supervisor_node,
        "extractor": extractor_node,
        "reconciler": reconciler_node,
        "gst_qa": qa_node,
        "comms": comms_node,
        "approval_gate": approval_node,
        "execute_action": execute_node,
    }
    for name, function in work.items():
        builder.add_node(name, guarded(name, function))
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", after_supervisor)
    for name in ("extractor", "reconciler", "gst_qa", "execute_action"):
        builder.add_conditional_edges(name, lambda state: guarded_target(state, "supervisor"))
    builder.add_conditional_edges("comms", lambda state: guarded_target(state, "approval_gate"))
    builder.add_conditional_edges("approval_gate", after_approval)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=deps.checkpointer)
