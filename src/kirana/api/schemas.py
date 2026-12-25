from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from kirana.domain.models import InvoiceData, PendingAction, ReconReport, Route


class SessionResponse(BaseModel):
    token: str
    expires_in: int


class ThreadResponse(BaseModel):
    thread_id: str


class FilesResponse(BaseModel):
    files: int


class StatusResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    status: Literal["ok", "unavailable"]


class MessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class MessageResponse(BaseModel):
    role: Literal["human", "ai"]
    content: str


class StateResponse(BaseModel):
    thread_id: str
    messages: list[MessageResponse] = Field(default_factory=list)
    lang: Literal["en", "hinglish"]
    invoices: list[InvoiceData]
    recon_report: ReconReport | None
    pending_action: PendingAction | None
    route_history: list[Route]
    action_result: str | None
    finished_reason: str | None
    interrupted: bool
    file_count: int
