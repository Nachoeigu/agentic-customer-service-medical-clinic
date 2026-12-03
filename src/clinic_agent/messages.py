"""Helpers for normalizing LangChain message content."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage


def message_text(message: BaseMessage) -> str:
    """Return plain text from a message whose content may be a block list."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in {"text", "text_delta"}:
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts).strip()


def last_ai_text(messages: Sequence[BaseMessage], fallback: str = "") -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = message_text(message)
            if text:
                return text
    return fallback
