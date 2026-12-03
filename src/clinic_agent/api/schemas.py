"""Request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

ThreadId = Annotated[
    str,
    Field(
        min_length=36,
        max_length=36,
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    ),
]


class ChatRequest(BaseModel):
    thread_id: ThreadId | None = None
    message: Annotated[str, Field(min_length=1, max_length=4_000)] | None = None
    confirmation: bool | None = None

    @model_validator(mode="after")
    def _check_single_action(self) -> ChatRequest:
        if (self.message is None) == (self.confirmation is None):
            raise ValueError("Provide exactly one of 'message' or 'confirmation'.")
        if self.confirmation is not None and self.thread_id is None:
            raise ValueError("'thread_id' is required when confirming an action.")
        if self.message is not None and not self.message.strip():
            raise ValueError("'message' cannot be blank.")
        return self


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "confirmation_required"]
    reply: str | None = None
    confirmation: dict[str, Any] | None = None
