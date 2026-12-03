from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from clinic_agent.messages import last_ai_text, message_text


def test_string_content() -> None:
    assert message_text(AIMessage(content="hello")) == "hello"


def test_block_content() -> None:
    message = AIMessage(
        content=[
            {"type": "text", "text": "first"},
            {"type": "tool_use", "id": "x", "name": "y", "input": {}},
            {"type": "text", "text": "second"},
        ]
    )
    assert message_text(message) == "first\nsecond"


def test_last_ai_text_skips_tool_messages() -> None:
    messages = [
        HumanMessage(content="hi"),
        AIMessage(content=""),
        AIMessage(content="final"),
    ]
    assert last_ai_text(messages, "fallback") == "final"
    assert last_ai_text([HumanMessage(content="hi")], "fallback") == "fallback"
