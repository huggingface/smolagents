# coding=utf-8
# Copyright 2024 HuggingFace Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from huggingface_hub import ChatCompletionOutputMessage

from smolagents.agents import CodeAgent
from smolagents.default_tools import FinalAnswerTool
from smolagents.models import (
    AmazonBedrockModel,
    AzureOpenAIModel,
    ChatMessage,
    ChatMessageToolCall,
    InferenceClientModel,
    LiteLLMModel,
    LiteLLMRouterModel,
    LlamaCppModel,
    MessageRole,
    MLXModel,
    Model,
    NvidiaModel,
    OpenAIModel,
    TransformersModel,
    VLLMModel,
    agglomerate_stream_deltas,
    get_clean_message_list,
    get_tool_call_from_text,
    get_tool_json_schema,
    parse_json_if_needed,
    remove_content_after_stop_sequences,
    supports_stop_parameter,
)
from smolagents.monitoring import TokenUsage
from smolagents.tools import tool

from .utils.markers import require_run_all


class TestModel:
    def test_prepare_completion_kwargs_parameter_precedence(self):
        """Test that self.kwargs have highest precedence and REMOVE_PARAMETER works correctly"""
        from smolagents.models import REMOVE_PARAMETER

        # Test with self.kwargs having highest precedence
        model = Model(max_tokens=100, temperature=0.5)
        completion_kwargs = model._prepare_completion_kwargs(
            messages=[ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])],
            max_tokens=50,  # This should be overridden by self.kwargs
            top_p=0.9,  # This should remain from kwargs
        )

        # self.kwargs should have highest precedence
        assert completion_kwargs["max_tokens"] == 100
        assert completion_kwargs["temperature"] == 0.5
        assert completion_kwargs["top_p"] == 0.9

        # Test REMOVE_PARAMETER functionality
        model_with_removal = Model(max_tokens=REMOVE_PARAMETER, temperature=0.7)
        completion_kwargs = model_with_removal._prepare_completion_kwargs(
            messages=[ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])],
            max_tokens=200,  # This should be removed by REMOVE_PARAMETER
            top_p=0.8,
        )

        # max_tokens should be removed, temperature should be set
        assert "max_tokens" not in completion_kwargs
        assert completion_kwargs["temperature"] == 0.7
        assert completion_kwargs["top_p"] == 0.8

    def test_openai_flatten_messages_as_text_survives_serialization_round_trip(self):
        with patch.object(OpenAIModel, "create_client"):
            model = OpenAIModel(model_id="local-model", flatten_messages_as_text=True)
            restored = OpenAIModel.from_dict(json.loads(json.dumps(model.to_dict())))

        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])]
        for candidate in (model, restored):
            response = MagicMock()
            response.choices[0].message.role = "assistant"
            response.choices[0].message.content = "OK"
            response.choices[0].message.tool_calls = None
            response.usage = None
            candidate.client.chat.completions.create.return_value = response

            candidate.generate(messages)

            assert candidate.client.chat.completions.create.call_args.kwargs["messages"][0]["content"] == "Hello"

    def test_hard_coded_flattening_is_not_passed_twice_from_dict(self):
        class HardCodedFlattenModel(Model):
            def __init__(self, model_id, **kwargs):
                super().__init__(model_id=model_id, flatten_messages_as_text=True, **kwargs)

        model = HardCodedFlattenModel(model_id="test-model")
        assert model.to_dict()["flatten_messages_as_text"] is True
        restored = HardCodedFlattenModel.from_dict(model.to_dict())
        assert restored.flatten_messages_as_text is True

    def test_agglomerate_stream_deltas(self):
        from smolagents.models import (
            ChatMessageStreamDelta,
            ChatMessageToolCallFunction,
            ChatMessageToolCallStreamDelta,
            agglomerate_stream_deltas,
        )
        from smolagents.monitoring import TokenUsage

        stream_deltas = [
            ChatMessageStreamDelta(
                content="Hi",
                tool_calls=[
                    ChatMessageToolCallStreamDelta(
                        index=0,
                        type="function",
                        function=ChatMessageToolCallFunction(arguments="", name="web_search", description=None),
                    )
                ],
                token_usage=None,
            ),
            ChatMessageStreamDelta(
                content=" everyone",
                tool_calls=[
                    ChatMessageToolCallStreamDelta(
                        index=0,
                        type="function",
                        function=ChatMessageToolCallFunction(arguments=' {"', name="web_search", description=None),
                    )
                ],
                token_usage=None,
            ),
            ChatMessageStreamDelta(
                content=", it's",
                tool_calls=[
                    ChatMessageToolCallStreamDelta(
                        index=0,
                        type="function",
                        function=ChatMessageToolCallFunction(
                            arguments='query": "current pope name and date of birth"}',
                            name="web_search",
                            description=None,
                        ),
                    )
                ],
                token_usage=None,
            ),
            ChatMessageStreamDelta(
                content="",
                tool_calls=None,
                token_usage=TokenUsage(input_tokens=1348, output_tokens=24),
            ),
        ]
        agglomerated_stream_delta = agglomerate_stream_deltas(stream_deltas)
        assert agglomerated_stream_delta.content == "Hi everyone, it's"
        assert (
            agglomerated_stream_delta.tool_calls[0].function.arguments
            == ' {"query": "current pope name and date of birth"}'
        )
        assert agglomerated_stream_delta.token_usage.total_tokens == 1372

    @pytest.mark.parametrize(
        "model_id, stop_sequences, should_contain_stop",
        [
            ("regular-model", ["stop1", "stop2"], True),  # Regular model should include stop
            ("openai/o3", ["stop1", "stop2"], False),  # o3 model should not include stop
            ("openai/o4-mini", ["stop1", "stop2"], False),  # o4-mini model should not include stop
            ("something/else/o3", ["stop1", "stop2"], False),  # Path ending with o3 should not include stop
            ("something/else/o4-mini", ["stop1", "stop2"], False),  # Path ending with o4-mini should not include stop
            ("o3", ["stop1", "stop2"], False),  # Exact o3 model should not include stop
            ("o4-mini", ["stop1", "stop2"], False),  # Exact o4-mini model should not include stop
            ("regular-model", None, False),  # None stop_sequences should not add stop parameter
        ],
    )
    def test_prepare_completion_kwargs_stop_sequences(self, model_id, stop_sequences, should_contain_stop):
        model = Model()
        model.model_id = model_id
        completion_kwargs = model._prepare_completion_kwargs(
            messages=[
                ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}]),
            ],
            stop_sequences=stop_sequences,
        )
        # Verify that the stop parameter is only included when appropriate
        if should_contain_stop:
            assert "stop" in completion_kwargs
            assert completion_kwargs["stop"] == stop_sequences
        else:
            assert "stop" not in completion_kwargs

    @pytest.mark.parametrize(
        "with_tools, tool_choice, expected_result",
        [
            # Default behavior: With tools but no explicit tool_choice, should default to "required"
            (True, ..., {"has_tool_choice": True, "value": "required"}),
            # Custom value: With tools and explicit tool_choice="auto"
            (True, "auto", {"has_tool_choice": True, "value": "auto"}),
            # Tool name as string
            (True, "valid_tool_function", {"has_tool_choice": True, "value": "valid_tool_function"}),
            # Tool choice as dictionary
            (
                True,
                {"type": "function", "function": {"name": "valid_tool_function"}},
                {"has_tool_choice": True, "value": {"type": "function", "function": {"name": "valid_tool_function"}}},
            ),
            # With tools but explicit None tool_choice: should exclude tool_choice
            (True, None, {"has_tool_choice": False, "value": None}),
            # Without tools: tool_choice should never be included
            (False, "required", {"has_tool_choice": False, "value": None}),
            (False, "auto", {"has_tool_choice": False, "value": None}),
            (False, None, {"has_tool_choice": False, "value": None}),
            (False, ..., {"has_tool_choice": False, "value": None}),
        ],
    )
    def test_prepare_completion_kwargs_tool_choice(self, with_tools, tool_choice, expected_result, example_tool):
        model = Model()
        kwargs = {"messages": [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])]}
        if with_tools:
            kwargs["tools_to_call_from"] = [example_tool]
        if tool_choice is not ...:
            kwargs["tool_choice"] = tool_choice

        completion_kwargs = model._prepare_completion_kwargs(**kwargs)

        if expected_result["has_tool_choice"]:
            assert "tool_choice" in completion_kwargs
            assert completion_kwargs["tool_choice"] == expected_result["value"]
        else:
            assert "tool_choice" not in completion_kwargs

    def test_get_json_schema_has_nullable_args(self):
        @tool
        def get_weather(location: str, celsius: bool | None = False) -> str:
            """
            Get weather in the next days at given location.
            Secretly this tool does not care about the location, it hates the weather everywhere.

            Args:
                location: the location
                celsius: the temperature type
            """
            return "The weather is UNGODLY with torrential rains and temperatures below -10°C"

        assert "nullable" in get_tool_json_schema(get_weather)["function"]["parameters"]["properties"]["celsius"]

    def test_chatmessage_has_model_dumps_json(self):
        message = ChatMessage("user", [{"type": "text", "text": "Hello!"}])
        data = json.loads(message.model_dump_json())
        assert data["content"] == [{"type": "text", "text": "Hello!"}]

    def test_chatmessage_from_dict_role_conversion(self):
        message_data = {
            "role": "user",
            "content": [{"type": "text", "text": "Hello!"}],
        }
        message = ChatMessage.from_dict(message_data)
        assert isinstance(message.role, MessageRole)
        assert message.role == MessageRole.USER
        assert message.role.value == "user"
        assert message.content == [{"type": "text", "text": "Hello!"}]

        message_data["role"] = MessageRole.ASSISTANT
        message2 = ChatMessage.from_dict(message_data)
        assert isinstance(message2.role, MessageRole)
        assert message2.role == MessageRole.ASSISTANT

    def test_get_clean_message_list_merges_consecutive_string_messages(self):
        messages = [
            {"role": "system", "content": "Start with FOO"},
            {"role": "system", "content": "End with BAR"},
            {"role": "user", "content": "Just say '.'"},
        ]

        assert get_clean_message_list(messages) == [
            {"role": MessageRole.SYSTEM, "content": "Start with FOO\nEnd with BAR"},
            {"role": MessageRole.USER, "content": "Just say '.'"},
        ]

    def test_get_clean_message_list_flattens_consecutive_string_messages(self):
        messages = [
            {"role": "system", "content": "Start with FOO"},
            {"role": "system", "content": "End with BAR"},
        ]

        assert get_clean_message_list(messages, flatten_messages_as_text=True) == [
            {"role": MessageRole.SYSTEM, "content": "Start with FOO\nEnd with BAR"},
        ]

    def test_get_clean_message_list_merges_string_with_text_blocks(self):
        messages = [
            {"role": "system", "content": "Start with FOO"},
            {"role": "system", "content": [{"type": "text", "text": "End with BAR"}]},
        ]

        assert get_clean_message_list(messages) == [
            {"role": MessageRole.SYSTEM, "content": [{"type": "text", "text": "Start with FOO\nEnd with BAR"}]},
        ]

    @pytest.mark.skipif(not sys.platform.startswith("darwin"), reason="requires macOS")
    def test_get_mlx_message_no_tool(self):
        model = MLXModel(model_id="HuggingFaceTB/SmolLM2-135M-Instruct", max_tokens=10)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}])]
        output = model(messages, stop_sequences=["great"]).content
        assert output.startswith("Hello")

    @pytest.mark.skipif(not sys.platform.startswith("darwin"), reason="requires macOS")
    def test_get_mlx_message_tricky_stop_sequence(self):
        # In this test HuggingFaceTB/SmolLM2-135M-Instruct generates the token ">'"
        # which is required to test capturing stop_sequences that have extra chars at the end.
        model = MLXModel(model_id="HuggingFaceTB/SmolLM2-135M-Instruct", max_tokens=100)
        stop_sequence = " print '>"
        messages = [
            ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": f"Please{stop_sequence}'"}]),
        ]
        # check our assumption that that ">" is followed by "'"
        assert model.tokenizer.vocab[">'"]
        assert model(messages, stop_sequences=[]).content == f"I'm ready to help you{stop_sequence}'"
        # check stop_sequence capture when output has trailing chars
        assert model(messages, stop_sequences=[stop_sequence]).content == "I'm ready to help you"

    def test_transformers_message_no_tool(self, monkeypatch):
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_DOWNLOAD_TIMEOUT", 30)  # instead of 10
        model = TransformersModel(
            model_id="HuggingFaceTB/SmolLM2-135M-Instruct",
            max_new_tokens=5,
            device_map="cpu",
            do_sample=False,
        )
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}])]
        output = model.generate(messages).content
        assert output == "Hello! I'm here"

        output = model.generate_stream(messages, stop_sequences=["great"])
        output_str = ""
        for el in output:
            output_str += el.content
        assert output_str == "Hello! I'm here"

    def test_transformers_message_vl_no_tool(self, shared_datadir, monkeypatch):
        monkeypatch.setattr("huggingface_hub.constants.HF_HUB_DOWNLOAD_TIMEOUT", 30)  # instead of 10
        import PIL.Image

        img = PIL.Image.open(shared_datadir / "000000039769.png")
        model = TransformersModel(
            model_id="llava-hf/llava-interleave-qwen-0.5b-hf",
            max_new_tokens=4,
            device_map="cpu",
            do_sample=False,
        )
        messages = [
            ChatMessage(
                role=MessageRole.USER,
                content=[{"type": "text", "text": "What is this?"}, {"type": "image", "image": img}],
            )
        ]
        output = model.generate(messages).content
        assert output == "I am a very"  # TODO: Investigate possible regression; see #1416

        output = model.generate_stream(messages, stop_sequences=["great"])
        output_str = ""
        for el in output:
            output_str += el.content
        assert output_str == "I am a very"  # TODO: Investigate possible regression; see #1416

    def test_parse_json_if_needed(self):
        args = "abc"
        parsed_args = parse_json_if_needed(args)
        assert parsed_args == "abc"

        args = '{"a": 3}'
        parsed_args = parse_json_if_needed(args)
        assert parsed_args == {"a": 3}

        args = "3"
        parsed_args = parse_json_if_needed(args)
        assert parsed_args == 3

        args = 3
        parsed_args = parse_json_if_needed(args)
        assert parsed_args == 3


class TestInferenceClientModel:
    def test_base_url_keeps_the_caller_model_and_leaves_the_client_its_base_url(self):
        """`InferenceClient` refuses `model` with `base_url`, so the model goes per request (#3230)."""
        model = InferenceClientModel(model_id="mlx-community/Llama-3.2-3B", base_url="http://127.0.0.1:8080/v1")

        assert model.client_kwargs["base_url"] == "http://127.0.0.1:8080/v1"
        assert "model" not in model.client_kwargs
        assert model.per_request_model is True

    def test_a_base_url_model_reaches_the_server_with_the_callers_model_id(self):
        """Without it the client sends its "dummy" placeholder and a local server answers 404 (#3230)."""
        model = InferenceClientModel(model_id="mlx-community/Llama-3.2-3B", base_url="http://127.0.0.1:8080/v1")
        model.client = MagicMock()
        response = model.client.chat_completion.return_value
        response.choices[0].message = ChatCompletionOutputMessage(role=MessageRole.ASSISTANT, content="ok")
        response.usage = MagicMock(prompt_tokens=1, completion_tokens=1)

        model([ChatMessage(role=MessageRole.USER, content="Test message")])

        assert model.client.chat_completion.call_args.kwargs["model"] == "mlx-community/Llama-3.2-3B"

    def test_a_model_without_a_base_url_still_gives_its_name_to_the_client(self):
        """The Inferences Providers path is unchanged: the client keeps the model (#3230)."""
        model = InferenceClientModel(model_id="Qwen/Qwen3-Next-80B-A3B-Thinking")

        assert model.client_kwargs["model"] == "Qwen/Qwen3-Next-80B-A3B-Thinking"
        assert "base_url" not in model.client_kwargs or model.client_kwargs["base_url"] is None
        assert model.per_request_model is False

    def test_client_kwargs_are_not_overwritten_by_defaults(self, monkeypatch):
        """Defaults must not wipe `client_kwargs`, and its token beats `HF_TOKEN` (#3397)."""
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        model = InferenceClientModel(
            model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
            client_kwargs={
                "provider": "together",
                "token": "hf_from_client_kwargs",
                "timeout": 600,
                "bill_to": "my-org",
                "headers": {"X-Trace": "1"},
            },
        )

        assert (model.client.provider, model.client.token, model.client.timeout) == (
            "together",
            "hf_from_client_kwargs",
            600,
        )
        assert model.client.headers["X-Trace"] == "1"
        assert model.client.headers["X-HF-Bill-To"] == "my-org"

    def test_explicit_arguments_win_over_client_kwargs(self):
        model = InferenceClientModel(
            model_id="test-model",
            provider="cerebras",
            token="hf_explicit",
            timeout=5,
            bill_to="explicit-org",
            client_kwargs={"provider": "together", "token": "hf_kwargs", "timeout": 600, "bill_to": "kwargs-org"},
        )

        assert (model.client.provider, model.client.token, model.client.timeout) == ("cerebras", "hf_explicit", 5)
        assert model.client.headers["X-HF-Bill-To"] == "explicit-org"

    def test_hf_token_and_timeout_have_last_resort_defaults(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_from_env")
        model = InferenceClientModel(model_id="test-model")

        assert (model.client.token, model.client.timeout) == ("hf_from_env", 120)

        model = InferenceClientModel(model_id="test-model", client_kwargs={"api_key": "hf_from_client_kwargs"})
        assert model.client.token == "hf_from_client_kwargs"

    def test_base_url_from_client_kwargs_is_never_mixed_with_model(self):
        """A `client_kwargs` base URL replaces the model, and an explicit one wins (#3397)."""
        model = InferenceClientModel(
            model_id="mlx-community/Llama-3.2-3B",
            client_kwargs={"base_url": "http://127.0.0.1:8080/v1"},
        )
        assert model.per_request_model is True
        assert "model" not in model.client_kwargs
        assert model.client.model == "http://127.0.0.1:8080/v1"

        model.client = MagicMock()
        response = model.client.chat_completion.return_value
        response.choices[0].message = ChatCompletionOutputMessage(role=MessageRole.ASSISTANT, content="ok")
        response.usage = MagicMock(prompt_tokens=1, completion_tokens=1)
        model([ChatMessage(role=MessageRole.USER, content="Test message")])
        assert model.client.chat_completion.call_args.kwargs["model"] == "mlx-community/Llama-3.2-3B"

        explicit = InferenceClientModel(
            model_id="test-model",
            base_url="http://explicit:8080/v1",
            client_kwargs={"base_url": "http://from-kwargs:8080/v1", "model": "stale-model"},
        )
        assert explicit.client_kwargs["base_url"] == "http://explicit:8080/v1"
        assert "model" not in explicit.client_kwargs

    def test_structured_outputs_use_a_provider_from_client_kwargs(self):
        """generate() must read `provider` from the merged `client_kwargs` (#3397)."""
        model = InferenceClientModel(model_id="test-model", client_kwargs={"provider": "cerebras"})
        model.client = MagicMock()
        response = model.client.chat_completion.return_value
        response.choices[0].message = ChatCompletionOutputMessage(role=MessageRole.ASSISTANT, content="ok")
        response.usage = None

        result = model.generate(
            [ChatMessage(role=MessageRole.USER, content="hi")], response_format={"type": "json_object"}
        )

        assert result.content == "ok"

    def test_call_with_custom_role_conversions(self):
        custom_role_conversions = {MessageRole.USER: MessageRole.SYSTEM}
        model = InferenceClientModel(model_id="test-model", custom_role_conversions=custom_role_conversions)
        model.client = MagicMock()
        mock_response = model.client.chat_completion.return_value
        mock_response.choices[0].message = ChatCompletionOutputMessage(role=MessageRole.ASSISTANT)
        messages = [ChatMessage(role=MessageRole.USER, content="Test message")]
        _ = model(messages)
        # Verify that the role conversion was applied
        assert model.client.chat_completion.call_args.kwargs["messages"][0]["role"] == "system", (
            "role conversion should be applied"
        )

    def test_init_model_with_tokens(self):
        model = InferenceClientModel(model_id="test-model", token="abc")
        assert model.client.token == "abc"

        model = InferenceClientModel(model_id="test-model", api_key="abc")
        assert model.client.token == "abc"

        with pytest.raises(ValueError, match="Received both `token` and `api_key` arguments."):
            InferenceClientModel(model_id="test-model", token="abc", api_key="def")

    def test_structured_outputs_with_unsupported_provider(self):
        with pytest.raises(
            ValueError, match="InferenceClientModel only supports structured outputs with these providers:"
        ):
            model = InferenceClientModel(model_id="test-model", token="abc", provider="some_provider")
            model.generate(
                messages=[ChatMessage(role=MessageRole.USER, content="Hello!")],
                response_format={"type": "json_object"},
            )

    @require_run_all
    def test_get_hfapi_message_no_tool(self):
        model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct", max_tokens=10)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}])]
        model(messages, stop_sequences=["great"])

    def test_generate_when_usage_is_none(self):
        """Test that InferenceClientModel.generate succeeds when endpoint omits usage metadata."""
        model = InferenceClientModel(model_id="test-model", token="test-token")
        model.client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.role = "assistant"
        mock_response.choices[0].message.content = "Response without usage metadata"
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage = None
        model.client.chat_completion.return_value = mock_response

        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])]
        result = model.generate(messages)

        assert result.content == "Response without usage metadata"
        assert result.token_usage is None

    @require_run_all
    def test_get_hfapi_message_no_tool_external_provider(self):
        model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct", provider="together", max_tokens=10)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}])]
        model(messages, stop_sequences=["great"])

    @require_run_all
    def test_get_hfapi_message_stream_no_tool(self):
        model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct", max_tokens=10)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}])]
        for el in model.generate_stream(messages, stop_sequences=["great"]):
            assert el.content is not None

    @require_run_all
    def test_get_hfapi_message_stream_no_tool_external_provider(self):
        model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct", provider="together", max_tokens=10)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}])]
        for el in model.generate_stream(messages, stop_sequences=["great"]):
            assert el.content is not None


class TestLiteLLMModel:
    @pytest.mark.parametrize(
        "model_id",
        [
            "groq/llama-3.3-70b",
            "cerebras/llama-3.3-70b",
            "mistral/mistral-tiny",
        ],
    )
    def test_call_different_providers_without_key(self, model_id):
        # Different litellm versions produce different error messages for missing API keys
        # This test checks for the presence of any common authentication-related error phrases
        possible_error_messages = [
            "Missing API Key",
            "Wrong API Key",
            "Invalid API Key",
            "The api_key client option must be set",
            "AuthenticationError",
            "Unauthorized",
            "Missing credentials",
        ]
        model = LiteLLMModel(model_id=model_id)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Test message"}])]
        # Test generate method
        with pytest.raises(Exception) as e:
            model.generate(messages)
        error_message = str(e)
        assert any(possible_error_message in error_message for possible_error_message in possible_error_messages), (
            f"Error message '{error_message}' does not contain any expected phrases"
        )
        # Test generate_stream method
        with pytest.raises(Exception) as e:
            for el in model.generate_stream(messages):
                assert el.content is not None
        error_message = str(e)
        assert any(possible_error_message in error_message for possible_error_message in possible_error_messages), (
            f"Error message '{error_message}' does not contain any expected phrases"
        )

    def test_retry_on_rate_limit_error(self):
        """Test that the retry mechanism does trigger on 429 rate limit errors"""
        import time

        # Patch RETRY_WAIT to 1 second for faster testing
        mock_litellm = MagicMock()

        with (
            patch("smolagents.models.RETRY_WAIT", 0.1),
            patch("smolagents.utils.random.random", side_effect=[0.1, 0.1]),
            patch("smolagents.models.LiteLLMModel.create_client", return_value=mock_litellm),
        ):
            model = LiteLLMModel(model_id="test-model")
            messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Test message"}])]

            # Create a mock response for successful call
            mock_success_response = MagicMock()
            mock_success_response.choices = [MagicMock()]
            # Set content directly (not through model_dump)
            mock_success_response.choices[0].message.content = "Success response"
            mock_success_response.choices[0].message.role = "assistant"
            mock_success_response.choices[0].message.tool_calls = None
            mock_success_response.usage.prompt_tokens = 10
            mock_success_response.usage.completion_tokens = 20

            # Create a 429 rate limit error
            rate_limit_error = Exception("Error code: 429 - Rate limit exceeded")

            # Mock the litellm client to raise an error twice, and then succeed
            model.client.completion.side_effect = [rate_limit_error, rate_limit_error, mock_success_response]

            # Measure time to verify retry wait time
            start_time = time.time()
            result = model.generate(messages)
            elapsed_time = time.time() - start_time

            # Verify that completion was called thrice (twice failed, once succeeded)
            assert model.client.completion.call_count == 3
            assert result.content == "Success response"
            assert result.token_usage.input_tokens == 10
            assert result.token_usage.output_tokens == 20

            # Verify that the wait time was around
            # 0.22s (1st retry) [0.1 * 2.0 * (1 + 1 * 0.1)]
            # + 0.48s (2nd retry) [0.22 * 2.0 * (1 + 1 * 0.1)]
            # = 0.704s (allow some tolerance)
            assert 0.67 <= elapsed_time <= 0.73

    def test_passing_flatten_messages(self):
        model = LiteLLMModel(model_id="groq/llama-3.3-70b", flatten_messages_as_text=False)
        assert not model.flatten_messages_as_text

        model = LiteLLMModel(model_id="fal/llama-3.3-70b", flatten_messages_as_text=True)
        assert model.flatten_messages_as_text


class TestLiteLLMRouterModel:
    @pytest.mark.parametrize(
        "model_id, expected",
        [
            ("llama-3.3-70b", False),
            ("llama-3.3-70b", True),
            ("mistral-tiny", True),
        ],
    )
    def test_flatten_messages_as_text(self, model_id, expected):
        model_list = [
            {"model_name": "llama-3.3-70b", "litellm_params": {"model": "groq/llama-3.3-70b"}},
            {"model_name": "llama-3.3-70b", "litellm_params": {"model": "cerebras/llama-3.3-70b"}},
            {"model_name": "mistral-tiny", "litellm_params": {"model": "mistral/mistral-tiny"}},
        ]
        model = LiteLLMRouterModel(model_id=model_id, model_list=model_list, flatten_messages_as_text=expected)
        assert model.flatten_messages_as_text is expected

    def test_create_client(self):
        model_list = [
            {"model_name": "llama-3.3-70b", "litellm_params": {"model": "groq/llama-3.3-70b"}},
            {"model_name": "llama-3.3-70b", "litellm_params": {"model": "cerebras/llama-3.3-70b"}},
        ]
        with patch("litellm.router.Router") as mock_router:
            router_model = LiteLLMRouterModel(
                model_id="model-group-1", model_list=model_list, client_kwargs={"routing_strategy": "simple-shuffle"}
            )
            # Ensure that the Router constructor was called with the expected keyword arguments
            mock_router.assert_called_once()
            assert mock_router.call_count == 1
            assert mock_router.call_args.kwargs["model_list"] == model_list
            assert mock_router.call_args.kwargs["routing_strategy"] == "simple-shuffle"
            assert router_model.client == mock_router.return_value

    @pytest.fixture
    def vllm_model_list(self):
        return [
            {
                "model_name": "vllm-group",
                "litellm_params": {
                    "model": "openai/my-model",
                    "api_base": "http://10.0.0.5:8000/v1",
                    "api_key": "sk-deployment",
                },
            }
        ]

    @pytest.fixture
    def mock_litellm_completion_response(self):
        import litellm

        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": "hi"}}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    @pytest.fixture
    def mock_litellm_completion_stream_response(self):
        from litellm.types.utils import ModelResponseStream, StreamingChoices, Usage

        return iter(
            [
                ModelResponseStream(
                    id="chatcmpl-test",
                    created=0,
                    choices=[StreamingChoices(index=0, delta={"role": "assistant", "content": "hi"})],
                ),
                ModelResponseStream(
                    id="chatcmpl-test",
                    created=0,
                    choices=[StreamingChoices(index=0, delta={}, finish_reason="stop")],
                    usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                ),
            ]
        )

    def test_generate_uses_deployment_credentials(self, vllm_model_list, mock_litellm_completion_response):
        """Unset model-level api_base/api_key must not override the credentials of each deployment."""
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "hi"}])]
        model = LiteLLMRouterModel(model_id="vllm-group", model_list=vllm_model_list)

        with patch("litellm.completion", return_value=mock_litellm_completion_response) as completion:
            model.generate(messages)

        assert completion.call_args.kwargs["api_base"] == "http://10.0.0.5:8000/v1"
        assert completion.call_args.kwargs["api_key"] == "sk-deployment"

    def test_generate_stream_uses_deployment_credentials(
        self, vllm_model_list, mock_litellm_completion_stream_response
    ):
        """Unset model-level api_base/api_key must not override the credentials of each deployment."""
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "hi"}])]
        model = LiteLLMRouterModel(model_id="vllm-group", model_list=vllm_model_list)

        with patch("litellm.completion", return_value=mock_litellm_completion_stream_response) as completion:
            deltas = list(model.generate_stream(messages))

        assert [delta.content for delta in deltas if delta.content] == ["hi"]
        assert completion.call_args.kwargs["api_base"] == "http://10.0.0.5:8000/v1"
        assert completion.call_args.kwargs["api_key"] == "sk-deployment"

    def test_explicit_credentials_override_deployments(self, vllm_model_list, mock_litellm_completion_response):
        """Explicit model-level api_base/api_key must still override every deployment's credentials."""
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "hi"}])]
        model = LiteLLMRouterModel(
            model_id="vllm-group",
            model_list=vllm_model_list,
            api_base="http://10.0.0.9:9000/v1",
            api_key="sk-router-override",
        )

        with patch("litellm.completion", return_value=mock_litellm_completion_response) as completion:
            model.generate(messages)

        assert completion.call_args.kwargs["api_base"] == "http://10.0.0.9:9000/v1"
        assert completion.call_args.kwargs["api_key"] == "sk-router-override"

    def test_generate_when_usage_is_none(self):
        """Test that LiteLLMModel.generate succeeds when endpoint omits usage metadata."""
        pytest.importorskip("litellm")
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.role = "assistant"
        mock_response.choices[0].message.content = "Response without usage metadata"
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage = None

        with patch("litellm.completion", return_value=mock_response):
            model = LiteLLMModel(model_id="gpt-4o-mini")
            messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])]
            result = model.generate(messages)

            assert result.content == "Response without usage metadata"
            assert result.token_usage is None


class TestRateLimitErrorClassification:
    @pytest.mark.parametrize(
        "message,expected",
        [
            ("Error code: 429 - Rate limit exceeded", True),
            ("429 RESOURCE_EXHAUSTED: Quota exceeded for metric generate requests per minute", True),
            ("Error code: 429 - {'error': {'type': 'insufficient_quota'}}", False),
        ],
    )
    def test_classification(self, message, expected):
        from smolagents.models import is_rate_limit_error

        assert is_rate_limit_error(Exception(message)) is expected

    def test_insufficient_quota_stops_after_first_call(self):
        import httpx
        import openai

        body = {
            "error": {
                "message": "You exceeded your current quota, please check your plan and billing details.",
                "type": "insufficient_quota",
                "param": None,
                "code": "insufficient_quota",
            }
        }
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        response = httpx.Response(429, request=request, json=body)
        quota_error = openai.RateLimitError(f"Error code: 429 - {body}", response=response, body=body["error"])

        with patch("openai.OpenAI"), patch("smolagents.models.RETRY_WAIT", 0):
            model = OpenAIModel(model_id="gpt-4o-mini", api_key="test-key")
        with patch.object(model.client.chat.completions, "create", side_effect=quota_error) as create:
            with pytest.raises(openai.RateLimitError):
                model.generate([ChatMessage(role=MessageRole.USER, content="Hello")])

        assert create.call_count == 1


class TestOpenAIModel:
    def test_client_kwargs_passed_correctly(self):
        model_id = "gpt-3.5-turbo"
        api_base = "https://api.openai.com/v1"
        api_key = "test_api_key"
        organization = "test_org"
        project = "test_project"
        client_kwargs = {"max_retries": 5}

        with patch("openai.OpenAI") as MockOpenAI:
            model = OpenAIModel(
                model_id=model_id,
                api_base=api_base,
                api_key=api_key,
                organization=organization,
                project=project,
                client_kwargs=client_kwargs,
            )
        MockOpenAI.assert_called_once_with(
            base_url=api_base, api_key=api_key, organization=organization, project=project, max_retries=5
        )
        assert model.client == MockOpenAI.return_value

    @require_run_all
    def test_streaming_tool_calls(self):
        model = OpenAIModel(model_id="gpt-4o-mini")
        messages = [
            ChatMessage(
                role=MessageRole.USER,
                content=[
                    {
                        "type": "text",
                        "text": "Hello! Please return the final answer 'blob' and the final answer 'blob2' in two parallel tool calls",
                    }
                ],
            ),
        ]
        for el in model.generate_stream(messages, tools_to_call_from=[FinalAnswerTool()]):
            if el.tool_calls:
                assert el.tool_calls[0].function.name == "final_answer"
                args = el.tool_calls[0].function.arguments
                if len(el.tool_calls) > 1:
                    assert el.tool_calls[1].function.name == "final_answer"
                    args2 = el.tool_calls[1].function.arguments
        assert args == '{"answer": "blob"}'
        assert args2 == '{"answer": "blob2"}'

    def test_stop_sequence_cutting_for_o4_mini(self):
        """Test that stop sequences are cut a posteriori for models that don't support stop parameter"""
        # Create a mock response that contains a stop sequence in the middle
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.role = "assistant"
        mock_response.choices[0].message.content = "This is some text<STOP>and this should be removed"
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 20

        with patch("openai.OpenAI") as MockOpenAI:
            mock_client = MagicMock()
            MockOpenAI.return_value = mock_client
            mock_client.chat.completions.create.return_value = mock_response

            model = OpenAIModel(model_id="o4-mini")
            messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])]
            result = model.generate(messages, stop_sequences=["<STOP>"])

            # Verify the stop sequence was removed
            assert result.content == "This is some text"
            assert "<STOP>" not in result.content
            assert "and this should be removed" not in result.content

    def test_generate_when_usage_is_none(self):
        """Test that OpenAIModel.generate succeeds when endpoint omits usage information."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.role = "assistant"
        mock_response.choices[0].message.content = "Response without usage metadata"
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage = None

        with patch("openai.OpenAI") as MockOpenAI:
            mock_client = MagicMock()
            MockOpenAI.return_value = mock_client
            mock_client.chat.completions.create.return_value = mock_response

            model = OpenAIModel(model_id="gpt-4o-mini")
            messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello"}])]
            result = model.generate(messages)

            assert result.content == "Response without usage metadata"
            assert result.token_usage is None


def make_stream_chunk(content=None, finish_reason=None, usage=None, with_choice=True):
    """Build an OpenAI-style chat completion chunk."""
    usage = SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
    choices = []
    if with_choice:
        delta = SimpleNamespace(content=content, tool_calls=None)
        choices = [SimpleNamespace(delta=delta, finish_reason=finish_reason)]
    return SimpleNamespace(choices=choices, usage=usage)


class TestApiModelStreamTokenUsage:
    """Streamed usage is a total for the whole request, however many chunks carry it."""

    @staticmethod
    def make_model(model_class, chunks):
        model = model_class(model_id="test-model", api_key="test-key")
        model.client = MagicMock()
        if model_class is LiteLLMModel:
            model.client.completion.return_value = iter(chunks)
        else:
            model.client.chat.completions.create.return_value = iter(chunks)
        return model

    @pytest.mark.parametrize("model_class", [OpenAIModel, LiteLLMModel, InferenceClientModel])
    @pytest.mark.parametrize(
        "chunks",
        [
            pytest.param(
                [
                    make_stream_chunk("Hello", usage=(100, 1)),
                    make_stream_chunk(" there", usage=(100, 2)),
                    make_stream_chunk("!", usage=(100, 3)),
                    make_stream_chunk(finish_reason="stop", usage=(100, 3)),
                ],
                id="usage_on_every_chunk",
            ),
            pytest.param(
                [
                    make_stream_chunk("Hello"),
                    make_stream_chunk(" there"),
                    make_stream_chunk("!", finish_reason="stop"),
                    make_stream_chunk(usage=(100, 3), with_choice=False),
                ],
                id="usage_on_final_chunk_only",
            ),
        ],
    )
    def test_generate_stream_reports_request_usage_once(self, model_class, chunks):
        model = self.make_model(model_class, chunks)
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hi"}])]

        deltas = list(model.generate_stream(messages))

        assert [delta.token_usage for delta in deltas if delta.token_usage] == [
            TokenUsage(input_tokens=100, output_tokens=3)
        ]
        message = agglomerate_stream_deltas(deltas)
        assert message.content == "Hello there!"
        assert message.token_usage == TokenUsage(input_tokens=100, output_tokens=3)

    @pytest.mark.parametrize("model_class", [OpenAIModel, LiteLLMModel, InferenceClientModel])
    def test_generate_stream_without_usage(self, model_class):
        model = self.make_model(model_class, [make_stream_chunk("Hello", finish_reason="stop")])
        messages = [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hi"}])]

        deltas = list(model.generate_stream(messages))

        assert all(delta.token_usage is None for delta in deltas)

    @pytest.mark.parametrize("model_class", [OpenAIModel, LiteLLMModel, InferenceClientModel])
    def test_streamed_planning_step_records_request_usage(self, model_class):
        chunks = [
            make_stream_chunk("Plan", usage=(100, 1)),
            make_stream_chunk(": step 1", usage=(100, 3)),
            make_stream_chunk(finish_reason="stop", usage=(100, 3)),
        ]
        agent = CodeAgent(
            tools=[], model=self.make_model(model_class, chunks), stream_outputs=True, planning_interval=1
        )

        planning_step = list(agent._generate_planning_step("Do it", is_first_step=True, step=1))[-1]

        assert planning_step.token_usage == TokenUsage(input_tokens=100, output_tokens=3)


class TestProviderResponseErrors:
    @pytest.mark.parametrize("model_class", [OpenAIModel, InferenceClientModel])
    def test_error_payload_includes_provider_message(self, model_class):
        model = model_class(model_id="test-model", api_key="test-key")
        model.client = MagicMock()
        response = SimpleNamespace(
            error={"message": "Provider returned error: upstream overloaded", "code": 502}, choices=None
        )
        if model_class is InferenceClientModel:
            model.client.chat_completion.return_value = response
        else:
            model.client.chat.completions.create.return_value = response

        with pytest.raises(RuntimeError, match=r"Provider returned error: upstream overloaded \(code 502\)"):
            model.generate([ChatMessage(role=MessageRole.USER, content="Hi")])

    @pytest.mark.parametrize("model_class", [OpenAIModel, InferenceClientModel])
    @pytest.mark.parametrize("choices", [None, []])
    def test_empty_choices_raise_clear_error(self, model_class, choices):
        model = model_class(model_id="test-model", api_key="test-key")
        model.client = MagicMock()
        response = SimpleNamespace(choices=choices)
        if model_class is InferenceClientModel:
            model.client.chat_completion.return_value = response
        else:
            model.client.chat.completions.create.return_value = response

        with pytest.raises(RuntimeError, match="response contained no choices"):
            model.generate([ChatMessage(role=MessageRole.USER, content="Hi")])


class TestLlamaCppModel:
    @pytest.mark.parametrize("openai_api_key", [None, "personal-openai-key"])
    def test_default_client_does_not_use_openai_environment_credentials(self, monkeypatch, openai_api_key):
        if openai_api_key is None:
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        else:
            monkeypatch.setenv("OPENAI_API_KEY", openai_api_key)

        with patch("openai.OpenAI") as MockOpenAI:
            model = LlamaCppModel(model_id="ggml-org/gpt-oss-20b-GGUF:MXFP4")

        MockOpenAI.assert_called_once_with(
            base_url="http://127.0.0.1:9931/v1",
            api_key="no-key-required",
            organization=None,
            project=None,
        )
        assert model.client == MockOpenAI.return_value

    def test_explicit_endpoint_and_key_overrides(self):
        with patch("openai.OpenAI") as MockOpenAI:
            LlamaCppModel(
                model_id="local-tool-model",
                api_base="http://127.0.0.1:12345/v1",
                api_key="local-test-key",
                client_kwargs={"max_retries": 5},
            )

        MockOpenAI.assert_called_once_with(
            base_url="http://127.0.0.1:12345/v1",
            api_key="local-test-key",
            organization=None,
            project=None,
            max_retries=5,
        )

    def test_generate_forwards_exact_model_id_tools_and_options(self):
        model_id = "ggml-org/gpt-oss-20b-GGUF:MXFP4"

        @tool
        def lookup_order(order_id: str) -> str:
            """Look up an order.

            Args:
                order_id: The order identifier to look up.
            """
            return f"Order {order_id} is ready."

        mock_response = MagicMock()
        mock_response.choices[0].message.role = "assistant"
        mock_response.choices[0].message.content = "Order A-10042 is ready."
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5

        with patch("openai.OpenAI"):
            model = LlamaCppModel(model_id=model_id, temperature=0.2, max_tokens=128)
            model.client.chat.completions.create.return_value = mock_response
            result = model.generate(
                [ChatMessage(role=MessageRole.USER, content="Look up order A-10042")],
                tools_to_call_from=[lookup_order],
                top_p=0.9,
            )

        completion_kwargs = model.client.chat.completions.create.call_args.kwargs
        assert completion_kwargs["model"] == model_id
        assert completion_kwargs["tools"] == [get_tool_json_schema(lookup_order)]
        assert completion_kwargs["tool_choice"] == "required"
        assert completion_kwargs["temperature"] == 0.2
        assert completion_kwargs["max_tokens"] == 128
        assert completion_kwargs["top_p"] == 0.9
        assert result.content == "Order A-10042 is ready."

    def test_public_import_and_serialization_round_trip(self):
        from smolagents import LlamaCppModel as PublicLlamaCppModel
        from smolagents.models import MODEL_REGISTRY

        assert PublicLlamaCppModel is LlamaCppModel
        assert MODEL_REGISTRY["LlamaCppModel"] is LlamaCppModel

        with patch("openai.OpenAI"):
            model = LlamaCppModel(
                model_id="organization/model-alias:Q4_K_M",
                api_base="http://127.0.0.1:12345/v1",
                api_key="local-test-key",
                temperature=0.3,
            )
            serialized = model.to_dict()
            restored = MODEL_REGISTRY["LlamaCppModel"].from_dict(serialized)

        assert serialized == {
            "model_id": "organization/model-alias:Q4_K_M",
            "api_base": "http://127.0.0.1:12345/v1",
            "temperature": 0.3,
        }
        assert "api_key" not in serialized
        assert restored.model_id == model.model_id
        assert restored.api_base == model.api_base
        assert restored.kwargs == model.kwargs
        assert restored.client_kwargs["api_key"] == "no-key-required"


class TestNvidiaModel:
    @pytest.mark.parametrize("openai_api_key", [None, "personal-openai-key"])
    def test_default_client_uses_nvidia_endpoint_and_environment_key(self, monkeypatch, openai_api_key):
        if openai_api_key is None:
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        else:
            monkeypatch.setenv("OPENAI_API_KEY", openai_api_key)
        monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-test-key")

        with patch("openai.OpenAI") as MockOpenAI:
            model = NvidiaModel(model_id="nvidia/nemotron-3.5-super-vl-120b-a12b")

        MockOpenAI.assert_called_once_with(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="nvidia-test-key",
            organization=None,
            project=None,
        )
        assert model.client == MockOpenAI.return_value

    def test_missing_nvidia_key_does_not_fall_back_to_openai_key(self, monkeypatch):
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "personal-openai-key")

        with patch("openai.OpenAI") as MockOpenAI:
            NvidiaModel(model_id="nvidia/nemotron-3.5-super-vl-120b-a12b")

        assert MockOpenAI.call_args.kwargs["api_key"] == "no-key-required"

    def test_explicit_endpoint_and_key_overrides(self, monkeypatch):
        monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-env-key")

        with patch("openai.OpenAI") as MockOpenAI:
            NvidiaModel(
                model_id="nvidia/nemotron-3.5-super-vl-120b-a12b",
                api_base="http://127.0.0.1:8000/v1",
                api_key="nvidia-explicit-key",
                client_kwargs={"max_retries": 5},
            )

        MockOpenAI.assert_called_once_with(
            base_url="http://127.0.0.1:8000/v1",
            api_key="nvidia-explicit-key",
            organization=None,
            project=None,
            max_retries=5,
        )

    def test_generate_forwards_exact_model_id_tools_and_options(self):
        model_id = "nvidia/nemotron-3.5-super-vl-120b-a12b"

        @tool
        def lookup_order(order_id: str) -> str:
            """Look up an order.

            Args:
                order_id: The order identifier to look up.
            """
            return f"Order {order_id} is ready."

        mock_response = MagicMock()
        mock_response.choices[0].message.role = "assistant"
        mock_response.choices[0].message.content = "Order A-10042 is ready."
        mock_response.choices[0].message.tool_calls = None
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5

        with patch("openai.OpenAI"):
            model = NvidiaModel(model_id=model_id, api_key="nvidia-test-key", temperature=0.2, max_tokens=128)
            model.client.chat.completions.create.return_value = mock_response
            result = model.generate(
                [ChatMessage(role=MessageRole.USER, content="Look up order A-10042")],
                tools_to_call_from=[lookup_order],
                top_p=0.9,
            )

        completion_kwargs = model.client.chat.completions.create.call_args.kwargs
        assert completion_kwargs["model"] == model_id
        assert completion_kwargs["tools"] == [get_tool_json_schema(lookup_order)]
        assert completion_kwargs["tool_choice"] == "required"
        assert completion_kwargs["temperature"] == 0.2
        assert completion_kwargs["max_tokens"] == 128
        assert completion_kwargs["top_p"] == 0.9
        assert result.content == "Order A-10042 is ready."

    def test_public_import_and_serialization_round_trip(self, monkeypatch):
        from smolagents import NvidiaModel as PublicNvidiaModel
        from smolagents.models import MODEL_REGISTRY

        assert PublicNvidiaModel is NvidiaModel
        assert MODEL_REGISTRY["NvidiaModel"] is NvidiaModel

        monkeypatch.setenv("NVIDIA_API_KEY", "nvidia-env-key")
        with patch("openai.OpenAI"):
            model = NvidiaModel(
                model_id="nvidia/nemotron-3.5-super-vl-120b-a12b",
                api_base="http://127.0.0.1:8000/v1",
                api_key="nvidia-explicit-key",
                temperature=0.3,
            )
            serialized = model.to_dict()
            restored = MODEL_REGISTRY["NvidiaModel"].from_dict(serialized)

        assert serialized == {
            "model_id": "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "api_base": "http://127.0.0.1:8000/v1",
            "temperature": 0.3,
        }
        assert "api_key" not in serialized
        assert "nvidia-explicit-key" not in json.dumps(serialized)
        assert restored.model_id == model.model_id
        assert restored.api_base == model.api_base
        assert restored.kwargs == model.kwargs
        assert restored.client_kwargs["api_key"] == "nvidia-env-key"


class TestAmazonBedrockModel:
    def test_client_for_bedrock(self):
        model_id = "us.amazon.nova-pro-v1:0"

        with patch("boto3.client") as MockBoto3:
            model = AmazonBedrockModel(
                model_id=model_id,
            )

        assert model.client == MockBoto3.return_value

    def get_bedrock_model(self, **kwargs):
        return AmazonBedrockModel(
            model_id="anthropic.claude-3-haiku-20240307-v1:0",
            client=MagicMock(),
            **kwargs,
        )

    def test_stop_sequences_sent_as_inference_config(self):
        model = self.get_bedrock_model()
        completion_kwargs = model._prepare_completion_kwargs(
            messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            stop_sequences=["STOP"],
        )
        assert completion_kwargs["inferenceConfig"] == {"stopSequences": ["STOP"]}
        assert "stop" not in completion_kwargs

    def test_stop_sequences_preserve_configured_inference_config(self):
        model = self.get_bedrock_model(inferenceConfig={"maxTokens": 100})
        completion_kwargs = model._prepare_completion_kwargs(
            messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            stop_sequences=["STOP"],
        )
        assert completion_kwargs["inferenceConfig"] == {"maxTokens": 100, "stopSequences": ["STOP"]}
        # The model's own configured inferenceConfig must not gain stop sequences from a single call
        assert model.kwargs["inferenceConfig"] == {"maxTokens": 100}

    def test_no_stop_sequences_no_inference_config(self):
        model = self.get_bedrock_model()
        completion_kwargs = model._prepare_completion_kwargs(
            messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        )
        assert "inferenceConfig" not in completion_kwargs

    def test_generate_passes_stop_sequences_to_converse(self):
        model = self.get_bedrock_model()
        model.client.converse.return_value = {
            "output": {"message": {"role": "assistant", "content": [{"text": "Hello"}], "tool_calls": []}},
            "usage": {"inputTokens": 1, "outputTokens": 1},
        }
        model.generate(
            [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            stop_sequences=["STOP"],
        )
        _, converse_kwargs = model.client.converse.call_args
        assert converse_kwargs["inferenceConfig"] == {"stopSequences": ["STOP"]}

    def test_generate_handles_missing_tool_calls(self):
        """Test that generate() handles responses without tool_calls key (issue #1941)."""
        model_id = "us.amazon.nova-pro-v1:0"

        with patch("boto3.client"):
            model = AmazonBedrockModel(model_id=model_id)

        # Mock a text-only response (no tool_calls key in message)
        mock_response = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Here is my response."}],
                }
            },
            "usage": {"inputTokens": 10, "outputTokens": 20},
        }
        model.client.converse.return_value = mock_response

        messages = [ChatMessage(role="user", content="Hello")]
        result = model.generate(messages)

        assert result.content == "Here is my response."
        assert result.tool_calls is None

    def test_generate_when_usage_is_none(self):
        """Test that AmazonBedrockModel.generate succeeds when response omits usage."""
        pytest.importorskip("boto3")
        model_id = "us.amazon.nova-pro-v1:0"

        with patch("boto3.client"):
            model = AmazonBedrockModel(model_id=model_id)

        mock_response = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Response without usage metadata"}],
                }
            },
        }
        model.client.converse.return_value = mock_response

        messages = [ChatMessage(role="user", content="Hello")]
        result = model.generate(messages)

        assert result.content == "Response without usage metadata"
        assert result.token_usage is None


class TestAzureOpenAIModel:
    def test_client_kwargs_passed_correctly(self):
        model_id = "gpt-3.5-turbo"
        api_key = "test_api_key"
        api_version = "2023-12-01-preview"
        azure_endpoint = "https://example-resource.azure.openai.com/"
        organization = "test_org"
        project = "test_project"
        client_kwargs = {"max_retries": 5}

        with patch("openai.OpenAI") as MockOpenAI, patch("openai.AzureOpenAI") as MockAzureOpenAI:
            model = AzureOpenAIModel(
                model_id=model_id,
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=azure_endpoint,
                organization=organization,
                project=project,
                client_kwargs=client_kwargs,
            )
        assert MockOpenAI.call_count == 0
        MockAzureOpenAI.assert_called_once_with(
            base_url=None,
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=azure_endpoint,
            organization=organization,
            project=project,
            max_retries=5,
        )
        assert model.client == MockAzureOpenAI.return_value


class TestTransformersModel:
    @pytest.mark.parametrize(
        "patching",
        [
            [
                (
                    "transformers.AutoModelForImageTextToText.from_pretrained",
                    {"side_effect": ValueError("Unrecognized configuration class")},
                ),
                ("transformers.AutoModelForCausalLM.from_pretrained", {}),
                ("transformers.AutoTokenizer.from_pretrained", {}),
            ],
            [
                ("transformers.AutoModelForImageTextToText.from_pretrained", {}),
                ("transformers.AutoProcessor.from_pretrained", {}),
            ],
        ],
    )
    def test_init(self, patching):
        with ExitStack() as stack:
            mocks = {target: stack.enter_context(patch(target, **kwargs)) for target, kwargs in patching}
            model = TransformersModel(
                model_id="test-model", device_map="cpu", torch_dtype="float16", trust_remote_code=True
            )
        assert model.model_id == "test-model"
        if "transformers.AutoTokenizer.from_pretrained" in mocks:
            assert model.model == mocks["transformers.AutoModelForCausalLM.from_pretrained"].return_value
            assert mocks["transformers.AutoModelForCausalLM.from_pretrained"].call_args.kwargs == {
                "device_map": "cpu",
                "torch_dtype": "float16",
                "trust_remote_code": True,
            }
            assert model.tokenizer == mocks["transformers.AutoTokenizer.from_pretrained"].return_value
            assert mocks["transformers.AutoTokenizer.from_pretrained"].call_args.args == ("test-model",)
            assert mocks["transformers.AutoTokenizer.from_pretrained"].call_args.kwargs == {"trust_remote_code": True}
        elif "transformers.AutoProcessor.from_pretrained" in mocks:
            assert model.model == mocks["transformers.AutoModelForImageTextToText.from_pretrained"].return_value
            assert mocks["transformers.AutoModelForImageTextToText.from_pretrained"].call_args.kwargs == {
                "device_map": "cpu",
                "torch_dtype": "float16",
                "trust_remote_code": True,
            }
            assert model.processor == mocks["transformers.AutoProcessor.from_pretrained"].return_value
            assert mocks["transformers.AutoProcessor.from_pretrained"].call_args.args == ("test-model",)
            assert mocks["transformers.AutoProcessor.from_pretrained"].call_args.kwargs == {"trust_remote_code": True}

    @pytest.mark.parametrize("is_vlm", [True, False])
    def test_init_pinned_revision_applies_to_tokenizer_and_processor(self, is_vlm):
        model_kwargs = {
            "revision": "abc123",
            "code_revision": "def456",
            "token": "hf_xxx",
            "cache_dir": "/tmp/cache",
            "subfolder": "weights",
        }
        expected_hub_kwargs = {
            "trust_remote_code": True,
            "revision": "abc123",
            "code_revision": "def456",
            "token": "hf_xxx",
            "cache_dir": "/tmp/cache",
        }
        vlm_kwargs = {} if is_vlm else {"side_effect": ValueError("Unrecognized configuration class")}
        with (
            patch("transformers.AutoModelForImageTextToText.from_pretrained", **vlm_kwargs) as vlm_model,
            patch("transformers.AutoModelForCausalLM.from_pretrained") as causal_model,
            patch("transformers.AutoProcessor.from_pretrained") as processor,
            patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
        ):
            TransformersModel(
                model_id="test-model", device_map="cpu", trust_remote_code=True, model_kwargs=model_kwargs
            )
        loaded_model, loaded_preprocessor = (vlm_model, processor) if is_vlm else (causal_model, tokenizer)
        # The model gets every model_kwarg, the tokenizer/processor only the Hub download settings (not subfolder)
        assert loaded_model.call_args.kwargs["subfolder"] == "weights"
        assert loaded_model.call_args.kwargs["revision"] == "abc123"
        assert loaded_preprocessor.call_args.args == ("test-model",)
        assert loaded_preprocessor.call_args.kwargs == expected_hub_kwargs

    @staticmethod
    def _make_mock_transformers_model(generate_fn):
        from types import SimpleNamespace

        from transformers import TextIteratorStreamer

        prompt_tensor = SimpleNamespace(shape=(1, 4))
        prompt_tensor.to = lambda device: prompt_tensor
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda *args, **kwargs: prompt_tensor,
            decode=lambda *args, **kwargs: "",
        )
        model = TransformersModel.__new__(TransformersModel)
        model.flatten_messages_as_text = True
        model.tool_name_key = "name"
        model.tool_arguments_key = "arguments"
        model.kwargs = {}
        model.model_id = "test-model"
        model._is_vlm = False
        model.apply_chat_template_kwargs = {}
        model.tokenizer = tokenizer
        model.model = SimpleNamespace(device="cpu", generate=generate_fn)
        model.streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        return model

    def test_generate_stream_propagates_generation_error(self):
        def failing_generate(**kwargs):
            raise RuntimeError("CUDA out of memory")

        model = self._make_mock_transformers_model(failing_generate)
        deltas = []
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            for delta in model.generate_stream([{"role": "user", "content": "hi"}]):
                deltas.append(delta)
        assert deltas == []

    def test_generate_stream_propagates_mid_stream_error(self):
        def failing_mid_stream(streamer, **kwargs):
            streamer.on_finalized_text("hello", stream_end=False)
            raise RuntimeError("mid-stream failure")

        model = self._make_mock_transformers_model(failing_mid_stream)
        deltas = []
        with pytest.raises(RuntimeError, match="mid-stream failure"):
            for delta in model.generate_stream([{"role": "user", "content": "hi"}]):
                deltas.append(delta.content)
        assert deltas == ["hello"]

    def test_generate_stream_early_close_does_not_leak_to_next_call(self):
        import threading

        call_count = {"n": 0}
        closed_event = threading.Event()
        first_finished = threading.Event()

        def two_call_generate(streamer, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                streamer.on_finalized_text("old-1", stream_end=False)
                closed_event.wait(timeout=2.0)
                streamer.on_finalized_text("old-2", stream_end=False)
                streamer.on_finalized_text("old-3", stream_end=True)
                first_finished.set()
            else:
                streamer.on_finalized_text("new-1", stream_end=False)
                streamer.on_finalized_text("new-2", stream_end=True)

        model = self._make_mock_transformers_model(two_call_generate)
        gen1 = model.generate_stream([{"role": "user", "content": "first"}])
        assert next(gen1).content == "old-1"
        closed_event.set()
        gen1.close()
        assert first_finished.wait(timeout=2.0)

        deltas2 = [delta.content for delta in model.generate_stream([{"role": "user", "content": "second"}])]
        assert deltas2 == ["new-1", "new-2"]

    def test_generate_stream_early_close_triggers_stopping_criteria(self):
        import time

        observed = {"criteria_len": 0, "cancelled": False}

        def cancellable_generate(streamer, stopping_criteria, **kwargs):
            observed["criteria_len"] = len(stopping_criteria)
            streamer.on_finalized_text("tok-1", stream_end=False)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if stopping_criteria[-1](None, None):
                    observed["cancelled"] = True
                    return
                time.sleep(0.01)

        model = self._make_mock_transformers_model(cancellable_generate)
        gen = model.generate_stream([{"role": "user", "content": "hi"}], stop_sequences=["END"])
        assert next(gen).content == "tok-1"
        gen.close()

        assert observed["criteria_len"] == 2
        assert observed["cancelled"] is True


def test_get_clean_message_list_basic():
    messages = [
        ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}]),
        ChatMessage(role=MessageRole.ASSISTANT, content=[{"type": "text", "text": "Hi there!"}]),
    ]
    result = get_clean_message_list(messages)
    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[0]["content"][0]["text"] == "Hello!"
    assert result[1]["role"] == "assistant"
    assert result[1]["content"][0]["text"] == "Hi there!"


@pytest.mark.parametrize(
    "messages,expected_roles,expected_texts",
    [
        (
            [
                {"role": "user", "content": [{"type": "text", "text": "Hello!"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi there!"}]},
            ],
            ["user", "assistant"],
            ["Hello!", "Hi there!"],
        ),
        (
            [
                {"role": "user", "content": [{"type": "text", "text": "How are you?"}]},
            ],
            ["user"],
            ["How are you?"],
        ),
    ],
)
def test_get_clean_message_list_with_dicts(messages, expected_roles, expected_texts):
    result = get_clean_message_list(messages)
    assert len(result) == len(messages)
    for i, msg in enumerate(result):
        assert msg["role"] == expected_roles[i]
        assert msg["content"][0]["text"] == expected_texts[i]


def test_get_clean_message_list_role_conversions():
    messages = [
        ChatMessage(role=MessageRole.TOOL_CALL, content=[{"type": "text", "text": "Calling tool..."}]),
        ChatMessage(role=MessageRole.TOOL_RESPONSE, content=[{"type": "text", "text": "Tool response"}]),
    ]
    result = get_clean_message_list(messages, role_conversions={"tool-call": "assistant", "tool-response": "user"})
    assert len(result) == 2
    assert result[0]["role"] == "assistant"
    assert result[0]["content"][0]["text"] == "Calling tool..."
    assert result[1]["role"] == "user"
    assert result[1]["content"][0]["text"] == "Tool response"


def test_remove_content_after_stop_sequences():
    content = "Hello<code>world!"
    stop_sequences = ["<code>"]
    removed_content = remove_content_after_stop_sequences(content, stop_sequences)
    assert removed_content == "Hello"


def test_remove_content_after_stop_sequences_handles_none():
    # Test with None stop sequence
    content = "Hello world!"
    removed_content = remove_content_after_stop_sequences(content, None)
    assert removed_content == content

    # Test with None content
    removed_content = remove_content_after_stop_sequences(None, ["<code>"])
    assert removed_content is None


@pytest.mark.parametrize(
    "convert_images_to_image_urls, expected_clean_message",
    [
        (
            False,
            dict(
                role=MessageRole.USER,
                content=[
                    {"type": "image", "image": "encoded_image"},
                    {"type": "image", "image": "second_encoded_image"},
                ],
            ),
        ),
        (
            True,
            dict(
                role=MessageRole.USER,
                content=[
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,encoded_image"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,second_encoded_image"}},
                ],
            ),
        ),
    ],
)
def test_get_clean_message_list_image_encoding(convert_images_to_image_urls, expected_clean_message):
    message = ChatMessage(
        role=MessageRole.USER,
        content=[{"type": "image", "image": b"image_data"}, {"type": "image", "image": b"second_image_data"}],
    )
    with patch("smolagents.models.encode_image_base64") as mock_encode:
        mock_encode.side_effect = ["encoded_image", "second_encoded_image"]
        result = get_clean_message_list([message], convert_images_to_image_urls=convert_images_to_image_urls)
        mock_encode.assert_any_call(b"image_data")
        mock_encode.assert_any_call(b"second_image_data")
        assert len(result) == 1
        assert result[0] == expected_clean_message


def test_get_clean_message_list_flatten_messages_as_text():
    messages = [
        ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hello!"}]),
        ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "How are you?"}]),
    ]
    result = get_clean_message_list(messages, flatten_messages_as_text=True)
    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert result[0]["content"] == "Hello!\nHow are you?"


@pytest.mark.parametrize(
    "model_class, model_kwargs, patching, expected_flatten_messages_as_text",
    [
        (AzureOpenAIModel, {}, ("openai.AzureOpenAI", {}), False),
        (InferenceClientModel, {}, ("huggingface_hub.InferenceClient", {}), False),
        (LiteLLMModel, {}, None, False),
        (LiteLLMModel, {"model_id": "ollama"}, None, True),
        (LiteLLMModel, {"model_id": "groq"}, None, True),
        (LiteLLMModel, {"model_id": "cerebras"}, None, True),
        (MLXModel, {}, ("mlx_lm.load", {"return_value": (MagicMock(), MagicMock())}), True),
        (OpenAIModel, {}, ("openai.OpenAI", {}), False),
        (OpenAIModel, {"flatten_messages_as_text": True}, ("openai.OpenAI", {}), True),
        (
            TransformersModel,
            {},
            [
                (
                    "transformers.AutoModelForImageTextToText.from_pretrained",
                    {"side_effect": ValueError("Unrecognized configuration class")},
                ),
                ("transformers.AutoModelForCausalLM.from_pretrained", {}),
                ("transformers.AutoTokenizer.from_pretrained", {}),
            ],
            True,
        ),
        (
            TransformersModel,
            {},
            [
                ("transformers.AutoModelForImageTextToText.from_pretrained", {}),
                ("transformers.AutoProcessor.from_pretrained", {}),
            ],
            False,
        ),
    ],
)
def test_flatten_messages_as_text_for_all_models(
    model_class, model_kwargs, patching, expected_flatten_messages_as_text
):
    with ExitStack() as stack:
        if isinstance(patching, list):
            for target, kwargs in patching:
                stack.enter_context(patch(target, **kwargs))
        elif patching:
            target, kwargs = patching
            stack.enter_context(patch(target, **kwargs))

        model = model_class(**{"model_id": "test-model", **model_kwargs})
    assert model.flatten_messages_as_text is expected_flatten_messages_as_text, f"{model_class.__name__} failed"


@pytest.mark.parametrize(
    "model_id,expected",
    [
        # Unsupported base models
        ("o3", False),
        ("o4-mini", False),
        ("gpt-5.1", False),
        ("gpt-5.2", False),
        ("gpt-5", False),
        ("gpt-5-mini", False),
        ("gpt-5-nano", False),
        ("gpt-5-turbo", False),
        ("gpt-5.2-mini", False),
        ("grok-4", False),
        ("grok-4-latest", False),
        ("grok-4.1", False),
        ("grok-3", False),
        ("grok-3-mini", False),
        ("grok-code-fast-1", False),
        # Unsupported versioned models
        ("o4-mini-2025-04-16", False),
        ("gpt-5-2025-01-01", False),
        # Unsupported models with path prefixes
        ("openai/o3", False),
        ("openai/o4-mini", False),
        ("openai/o3-2025-04-16", False),
        ("openai/o4-mini-2025-04-16", False),
        ("openai/gpt-5.2", False),
        ("openai/gpt-5.2-mini", False),
        ("openai/gpt-5.2-2025-01-01", False),
        ("oci/xai.grok-4", False),
        ("oci/xai.grok-3-mini", False),
        # Supported models
        ("o3-mini", True),
        ("gpt-4", True),
        ("claude-3-5-sonnet", True),
        ("mistral-large", True),
        # Supported models with path prefixes
        ("openai/gpt-4", True),
        ("anthropic/claude-3-5-sonnet", True),
        ("anthropic/claude-opus-4-5", True),
        ("mistralai/mistral-large", True),
        # Edge cases
        ("", True),  # Empty string doesn't match pattern
        ("o3x", True),  # Not exactly o3
        ("o4x", True),  # Not exactly o4
        ("gpt-5x", False),
        ("gpt-50", False),
        ("o3_mini", True),  # Not o3-mini format
        ("prefix-o3", True),  # o3 not at start
    ],
)
def test_supports_stop_parameter(model_id, expected):
    """Test the supports_stop_parameter function with various model IDs"""
    assert supports_stop_parameter(model_id) == expected, f"Failed for model_id: {model_id}"


class TestVLLMModel:
    def test_init_uses_engine_tokenizer(self, monkeypatch):
        # The engine loads the tokenizer with the model's revision: reuse it instead of downloading one from main
        mock_llm_cls = MagicMock()
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=mock_llm_cls))
        with patch("smolagents.models._is_package_available", return_value=True):
            model = VLLMModel(model_id="test-model", model_kwargs={"revision": "abc123", "trust_remote_code": True})
        mock_llm_cls.assert_called_once_with(model="test-model", revision="abc123", trust_remote_code=True)
        assert model.tokenizer is mock_llm_cls.return_value.get_tokenizer.return_value

    @pytest.mark.parametrize(
        "chat_template_output, expected_prompt",
        [
            ("formatted prompt", "formatted prompt"),
            ([1, 2, 3], {"prompt_token_ids": [1, 2, 3]}),  # Mistral tokenizers may ignore tokenize=False
        ],
    )
    def test_generate_supports_text_and_token_ids_prompts(self, chat_template_output, expected_prompt, monkeypatch):
        mock_llm_cls = MagicMock()
        mock_sampling_params = SimpleNamespace(StructuredOutputsParams=MagicMock())
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=mock_llm_cls, SamplingParams=MagicMock()))
        monkeypatch.setitem(sys.modules, "vllm.sampling_params", mock_sampling_params)
        mock_llm = mock_llm_cls.return_value
        mock_llm.get_tokenizer.return_value.apply_chat_template.return_value = chat_template_output
        mock_output = SimpleNamespace(text="Hello!", token_ids=[4, 5])
        mock_llm.generate.return_value = [SimpleNamespace(prompt_token_ids=[1, 2, 3], outputs=[mock_output])]
        with patch("smolagents.models._is_package_available", return_value=True):
            model = VLLMModel(model_id="test-model")
        result = model.generate([ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "Hi"}])])
        assert mock_llm.generate.call_args.args == (expected_prompt,)
        assert result.content == "Hello!"


class TestGetToolCallFromText:
    @pytest.fixture(autouse=True)
    def mock_uuid4(self):
        with patch("uuid.uuid4", return_value="test-uuid"):
            yield

    def test_get_tool_call_from_text_basic(self):
        text = '{"name": "weather_tool", "arguments": "New York"}'
        result = get_tool_call_from_text(text, "name", "arguments")
        assert isinstance(result, ChatMessageToolCall)
        assert result.id == "test-uuid"
        assert result.type == "function"
        assert result.function.name == "weather_tool"
        assert result.function.arguments == "New York"

    def test_get_tool_call_from_text_name_key_missing(self):
        text = '{"action": "weather_tool", "arguments": "New York"}'
        with pytest.raises(ValueError) as exc_info:
            get_tool_call_from_text(text, "name", "arguments")
        error_msg = str(exc_info.value)
        assert "Tool call needs to have a key 'name'" in error_msg
        assert "'action', 'arguments'" in error_msg

    def test_get_tool_call_from_text_json_object_args(self):
        text = '{"name": "weather_tool", "arguments": {"city": "New York"}}'
        result = get_tool_call_from_text(text, "name", "arguments")
        assert result.function.arguments == {"city": "New York"}

    def test_get_tool_call_from_text_json_string_args(self):
        text = '{"name": "weather_tool", "arguments": "{\\"city\\": \\"New York\\"}"}'
        result = get_tool_call_from_text(text, "name", "arguments")
        assert result.function.arguments == {"city": "New York"}

    def test_get_tool_call_from_text_missing_args(self):
        text = '{"name": "weather_tool"}'
        result = get_tool_call_from_text(text, "name", "arguments")
        assert result.function.arguments is None

    def test_get_tool_call_from_text_custom_keys(self):
        text = '{"tool": "weather_tool", "params": "New York"}'
        result = get_tool_call_from_text(text, "tool", "params")
        assert result.function.name == "weather_tool"
        assert result.function.arguments == "New York"

    def test_get_tool_call_from_text_numeric_args(self):
        text = '{"name": "calculator", "arguments": 42}'
        result = get_tool_call_from_text(text, "name", "arguments")
        assert result.function.name == "calculator"
        assert result.function.arguments == 42


@pytest.mark.parametrize(
    "model_class,model_id",
    [
        (LiteLLMModel, "gpt-4o-mini"),
        (OpenAIModel, "gpt-4o-mini"),
    ],
)
def test_tool_calls_json_serialization(model_class, model_id):
    """Test that tool_calls from various API models (Pydantic, dataclass, dict) are properly converted to dataclasses and can be JSON serialized.
    This tests the horizontal fix that ensures all models (LiteLLM, OpenAI, InferenceClient, AmazonBedrock)
    properly convert tool_calls to dataclasses regardless of the source format (Pydantic models, dataclasses, or dicts).
    """
    tool_arguments = "test_result"
    messages = [
        ChatMessage(
            role=MessageRole.USER,
            content=[
                {
                    "type": "text",
                    "text": "Hello! Please return the final answer 'hi there' in a tool call",
                }
            ],
        ),
    ]

    if model_class == OpenAIModel:
        from openai.types.chat.chat_completion import ChatCompletion, Choice
        from openai.types.chat.chat_completion_message import ChatCompletionMessage
        from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
        from openai.types.completion_usage import CompletionUsage

        response = ChatCompletion(
            id="chatcmpl-test",
            created=0,
            model="gpt-4o-mini-2024-07-18",
            object="chat.completion",
            choices=[
                Choice(
                    finish_reason="tool_calls",
                    index=0,
                    logprobs=None,
                    message=ChatCompletionMessage(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_test",
                                type="function",
                                function=Function(name="final_answer", arguments=tool_arguments),
                            )
                        ],
                    ),
                )
            ],
            usage=CompletionUsage(prompt_tokens=69, completion_tokens=15, total_tokens=84),
        )
        client = MagicMock()
        client.chat.completions.create.return_value = response
        create_call = client.chat.completions.create
        patch_target = "smolagents.models.OpenAIModel.create_client"
    elif model_class == LiteLLMModel:
        from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, Message, ModelResponse, Usage

        response = ModelResponse(
            id="chatcmpl-test",
            created=0,
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_test",
                                type="function",
                                function=Function(name="final_answer", arguments=tool_arguments),
                            )
                        ],
                        function_call=None,
                        provider_specific_fields={"refusal": None, "annotations": []},
                    ),
                )
            ],
            usage=Usage(prompt_tokens=69, completion_tokens=15, total_tokens=84),
            model="gpt-4o-mini-2024-07-18",
        )
        client = MagicMock()
        client.completion.return_value = response
        create_call = client.completion
        patch_target = "smolagents.models.LiteLLMModel.create_client"
    else:
        raise ValueError(f"Unexpected model class: {model_class}")

    with patch(patch_target, return_value=client):
        model = model_class(model_id=model_id)
        result = model.generate(messages, tools_to_call_from=[FinalAnswerTool()])

    assert create_call.call_count == 1

    # Verify tool_calls are converted to dataclasses
    assert result.tool_calls is not None
    assert len(result.tool_calls) > 0
    assert isinstance(result.tool_calls[0], ChatMessageToolCall)

    # The critical test: verify JSON serialization works
    json_str = result.model_dump_json()
    data = json.loads(json_str)
    assert "tool_calls" in data
    assert len(data["tool_calls"]) > 0
    assert data["tool_calls"][0]["function"]["name"] == "final_answer"
    assert data["tool_calls"][0]["function"]["arguments"] == "test_result"
