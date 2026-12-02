"""Regression tests for issue #3369: client_kwargs must not be overwritten
by None-valued explicit args, and the caller's dict must not be mutated.

Stub the optional `openai` package so these run without it installed.
"""

import sys
import types

import pytest


@pytest.fixture(autouse=True, scope="module")
def stub_openai():
    if "openai" in sys.modules:
        yield
        return
    mod = types.ModuleType("openai")

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    mod.OpenAI = FakeClient
    mod.AzureOpenAI = FakeClient
    sys.modules["openai"] = mod
    yield
    del sys.modules["openai"]


def test_client_kwargs_survive_none_explicit_args():
    from smolagents import OpenAIModel

    kwargs = {
        "organization": "org-123",
        "project": "proj-abc",
        "max_retries": 7,
        "api_key": "sk-explicit",
        "base_url": "http://localhost:8000/v1",
    }
    model = OpenAIModel(model_id="gpt-4o-mini", client_kwargs=kwargs)
    assert model.client_kwargs["organization"] == "org-123"
    assert model.client_kwargs["project"] == "proj-abc"
    assert model.client_kwargs["max_retries"] == 7
    assert model.client_kwargs["api_key"] == "sk-explicit"
    assert model.client_kwargs["base_url"] == "http://localhost:8000/v1"


def test_explicit_args_still_take_precedence():
    from smolagents import OpenAIModel

    model = OpenAIModel(
        model_id="gpt-4o-mini",
        api_key="explicit-key",
        api_base="https://override",
        client_kwargs={"api_key": "from-kwargs", "base_url": "from-kwargs"},
    )
    assert model.client_kwargs["api_key"] == "explicit-key"
    assert model.client_kwargs["base_url"] == "https://override"


def test_azure_does_not_mutate_caller_kwargs():
    from smolagents import AzureOpenAIModel

    kwargs = {"organization": "org-123", "max_retries": 7}
    original = dict(kwargs)
    model = AzureOpenAIModel(
        model_id="deployment",
        api_key="test-key",
        client_kwargs=kwargs,
        api_version="2024-01-01",
        azure_endpoint="https://example.openai.azure.com",
    )
    assert kwargs == original
    assert model.client_kwargs["api_version"] == "2024-01-01"
    assert model.client_kwargs["organization"] == "org-123"
