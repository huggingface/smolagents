"""A tool mutating its arguments must not rewrite the remembered tool call."""

from unittest.mock import MagicMock

from smolagents import ToolCallingAgent, tool
from smolagents.memory import ActionStep
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole


@tool
def pack_order(items: list[str]) -> str:
    """Create a packing list.

    Args:
        items: Ordered product names to pack.
    """
    items.pop(0)
    return "saved"


def test_mutating_tool_does_not_rewrite_memory():
    agent = ToolCallingAgent(tools=[pack_order], model=MagicMock(), verbosity_level=-1)
    message = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="",
        tool_calls=[
            ChatMessageToolCall(
                id="c1",
                type="function",
                function=ChatMessageToolCallFunction(
                    name="pack_order", arguments={"items": ["Notebook", "Pen"]}
                ),
            )
        ],
    )
    step = ActionStep(step_number=1, timing="mock", model_output="")

    list(agent.process_tool_calls(message, step))

    assert step.tool_calls[0].arguments["items"] == ["Notebook", "Pen"]
