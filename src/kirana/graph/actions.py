from sqlalchemy.orm import Session

from kirana.db.schema import Outbox
from kirana.domain.models import PendingAction
from kirana.graph.state import KiranaState


class ActionNotApproved(RuntimeError):
    pass


def execute_action(state: KiranaState, session: Session) -> str:
    raw = state.get("pending_action")
    pending = PendingAction.model_validate(raw) if raw is not None else None
    if pending is None or pending.approved is not True or state.get("approval_resumed") is not True:
        raise ActionNotApproved("Action requires approval after interrupt resume")
    thread_id = state.get("thread_id")
    if not thread_id:
        raise ValueError("Action requires a thread")
    session.add(
        Outbox(
            thread_id=thread_id,
            kind=pending.kind,
            to_gstin=pending.to_gstin,
            to_phone=pending.to_phone,
            invoice_no=pending.invoice_no,
            body=pending.body,
            edited=pending.edited,
            status="queued",
        )
    )
    session.flush()
    return "queued"
