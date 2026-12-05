"""Closing a generate_stream generator releases the owned SDK stream."""

from types import SimpleNamespace

from smolagents import OpenAIModel


class FakeStream:
    def __init__(self):
        self.closed = False

    def __iter__(self):
        yield SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(delta=SimpleNamespace(content="hi", tool_calls=None))],
        )

    def close(self):
        self.closed = True


def test_closing_generator_closes_sdk_stream():
    stream = FakeStream()
    model = OpenAIModel(model_id="gpt-4o", api_key="test-key")
    model.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: stream))
    )

    generator = model.generate_stream([{"role": "user", "content": "hi"}])
    next(generator)
    generator.close()

    assert stream.closed
