"""Streaming planning steps must accumulate input tokens across deltas."""

from smolagents import CodeAgent
from smolagents.memory import PlanningStep
from smolagents.models import ChatMessage, ChatMessageStreamDelta, Model, TokenUsage


class FakeStreamingModel(Model):
    """Streams prompt tokens on the first delta only, like TransformersModel."""

    def __init__(self):
        super().__init__(model_id="fake")

    def _reply(self, stop_sequences):
        if stop_sequences and "<end_plan>" in stop_sequences:
            return "1. Answer.\n"
        return "Thought: done.\n<code>\nfinal_answer('ok')\n</code>"

    def generate(self, messages, stop_sequences=None, **kwargs):
        return ChatMessage(
            role="assistant",
            content=self._reply(stop_sequences),
            token_usage=TokenUsage(input_tokens=1500, output_tokens=8),
        )

    def generate_stream(self, messages, stop_sequences=None, **kwargs):
        for i, ch in enumerate(self._reply(stop_sequences)):
            yield ChatMessageStreamDelta(
                content=ch,
                token_usage=TokenUsage(input_tokens=1500 if i == 0 else 0, output_tokens=1),
            )


def test_streaming_plan_counts_input_tokens():
    agent = CodeAgent(
        tools=[],
        model=FakeStreamingModel(),
        planning_interval=1,
        stream_outputs=True,
        verbosity_level=0,
    )
    agent.run("Say ok.")

    plan = next(s for s in agent.memory.steps if isinstance(s, PlanningStep))
    assert plan.token_usage.input_tokens == 1500
