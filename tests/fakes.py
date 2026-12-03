from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Deterministic model: returns preset messages and ignores tool binding."""

    responses: list[AIMessage]
    calls: int = 0

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    @property
    def _llm_type(self) -> str:
        return "scripted"


def assistant_message(
    text: str = "", *, tool_calls: list[dict[str, Any]] | None = None
) -> AIMessage:
    return AIMessage(content=text, tool_calls=tool_calls or [])


def tool_call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {"name": name, "args": arguments, "id": call_id, "type": "tool_call"}


class ProviderError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__("provider failure")
        self.status_code = status_code


class FailingChatModel(BaseChatModel):
    status_code: int = 403

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise ProviderError(self.status_code)

    def bind_tools(self, tools: Any, **kwargs: Any) -> FailingChatModel:
        return self

    @property
    def _llm_type(self) -> str:
        return "failing"
