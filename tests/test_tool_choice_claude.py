import pytest

from smolagents.models import Model
from smolagents.tools import tool


@tool
def _echo(text: str) -> str:
    """Echo text.

    Args:
        text: Input text.
    """
    return text


class _DummyModel(Model):
    def generate(self, messages, **kwargs):
        raise NotImplementedError


@pytest.mark.parametrize(
    "model_id",
    [
        "anthropic/claude-opus-5-5",
        "anthropic/claude-sonnet-5-6",
        "claude-fable-5-1",
        "bedrock/anthropic.claude-mythos-5-2",
    ],
)
def test_prepare_completion_kwargs_downgrades_required_tool_choice_for_claude_5(model_id: str) -> None:
    model = _DummyModel(model_id=model_id)
    kwargs = model._prepare_completion_kwargs(
        messages=[{"role": "user", "content": "hi"}],
        tools_to_call_from=[_echo],
    )
    assert kwargs["tool_choice"] == "auto"


def test_prepare_completion_kwargs_keeps_required_tool_choice_for_other_models() -> None:
    model = _DummyModel(model_id="anthropic/claude-sonnet-4-5")
    kwargs = model._prepare_completion_kwargs(
        messages=[{"role": "user", "content": "hi"}],
        tools_to_call_from=[_echo],
    )
    assert kwargs["tool_choice"] == "required"
