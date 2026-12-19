"""A rejected mixed final_answer batch must not run the other tools."""

from smolagents import ToolCallingAgent, tool
from smolagents.models import ChatMessage, ChatMessageToolCall, ChatMessageToolCallFunction, MessageRole, Model
from smolagents.memory import ActionStep
from smolagents.utils import AgentError

writes = []


@tool
def save_record(record: str) -> str:
    """Save a record.

    Args:
        record: Record to save.
    """
    writes.append(record)
    return "saved"


class StubModel(Model):
    def __init__(self):
        super().__init__(model_id="stub")
        self.turn = 0

    def generate(self, messages, **kwargs):
        self.turn += 1
        calls = [
            ChatMessageToolCall(
                function=ChatMessageToolCallFunction(arguments={"answer": "done"}, name="final_answer"),
                id="a",
                type="function",
            )
        ]
        if self.turn == 1:
            calls.append(
                ChatMessageToolCall(
                    function=ChatMessageToolCallFunction(arguments={"record": "A"}, name="save_record"),
                    id="b",
                    type="function",
                )
            )
        return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=calls)


def test_other_tool_does_not_run_in_rejected_batch():
    writes.clear()
    agent = ToolCallingAgent(model=StubModel(), tools=[save_record], verbosity_level=-1)

    agent.run("Save record A")

    assert writes == []
    first_action = next(s for s in agent.memory.steps if isinstance(s, ActionStep))
    assert isinstance(first_action.error, AgentError)
