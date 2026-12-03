"""Interactive terminal channel, useful for local demos without HTTP."""

from __future__ import annotations

from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from clinic_agent.bootstrap import create_runtime
from clinic_agent.config import get_settings
from clinic_agent.messages import last_ai_text
from clinic_agent.observability import configure_logging

YES = frozenset({"yes", "y", "confirm"})


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, json_output=False)
    runtime = create_runtime(settings)
    config = {"configurable": {"thread_id": f"cli:{uuid4()}"}}

    print(f"{settings.clinic_name} assistant. Type 'exit' to quit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text or text.lower() in {"exit", "quit"}:
            break

        snapshot = runtime.graph.get_state(config)
        if snapshot.interrupts:
            result = runtime.graph.invoke(Command(resume=text.lower() in YES), config)
        else:
            result = runtime.graph.invoke({"messages": [HumanMessage(content=text)]}, config)

        interrupts = result.get("__interrupt__") or ()
        if interrupts:
            payload = interrupts[0].value
            print(f"Assistant: {payload.get('message', 'Please confirm.')}")
            for action in payload.get("actions", []):
                print(f"  - {action.get('summary')}")
            print("(reply yes or no)")
            continue

        print(f"Assistant: {last_ai_text(result['messages'], 'Sorry, please try again.')}\n")


if __name__ == "__main__":
    main()
