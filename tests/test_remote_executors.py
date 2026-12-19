import gc
import importlib
import io
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import docker
import PIL.Image
import pytest
from rich.console import Console

from smolagents.default_tools import FinalAnswerTool, WikipediaSearchTool
from smolagents.local_python_executor import CodeOutput
from smolagents.monitoring import AgentLogger, LogLevel
from smolagents.remote_executors import (
    AmberExecutor,
    BlaxelExecutor,
    DockerExecutor,
    E2BExecutor,
    ModalExecutor,
    RemotePythonExecutor,
)
from smolagents.serialization import SerializationError
from smolagents.utils import AgentError

from .utils.markers import require_run_all


class TestRemotePythonExecutor:
    def test_send_tools_empty_tools(self):
        executor = RemotePythonExecutor(additional_imports=[], logger=MagicMock())
        executor.run_code_raise_errors = MagicMock()
        executor.send_tools({})
        assert executor.run_code_raise_errors.call_count == 1
        # No new packages should be installed
        assert "!pip install" not in executor.run_code_raise_errors.call_args.args[0]

    def test_send_variables_with_empty_dict_is_noop(self):
        executor = RemotePythonExecutor(additional_imports=[], logger=MagicMock())
        executor.run_code_raise_errors = MagicMock()
        executor.send_variables({})
        assert executor.run_code_raise_errors.call_count == 0

    def test_send_variables_non_empty_generates_executable_deserializer_code(self):
        executor = RemotePythonExecutor(additional_imports=[], logger=MagicMock(), allow_pickle=False)
        executor.run_code_raise_errors = MagicMock()

        variables = {
            "counter": 1,
            "tags": ("a", "b"),
            "blob": b"binary",
        }
        executor.send_variables(variables)

        sent_code = executor.run_code_raise_errors.call_args.args[0]
        remote_scope = {}
        exec(sent_code, remote_scope, remote_scope)

        assert remote_scope["counter"] == 1
        assert remote_scope["tags"] == ("a", "b")
        assert remote_scope["blob"] == b"binary"

    def test_send_variables_allow_pickle_handles_prefixed_payload(self):
        executor = RemotePythonExecutor(additional_imports=[], logger=MagicMock(), allow_pickle=True)
        executor.run_code_raise_errors = MagicMock()

        variables = {"error": ValueError("boom")}
        executor.send_variables(variables)

        sent_code = executor.run_code_raise_errors.call_args.args[0]
        remote_scope = {}
        exec(sent_code, remote_scope, remote_scope)

        assert isinstance(remote_scope["error"], ValueError)
        assert str(remote_scope["error"]) == "boom"

    def test_deserialize_final_answer_rejects_unprefixed_payload(self):
        with pytest.raises(SerializationError, match="Unknown final answer format"):
            RemotePythonExecutor._deserialize_final_answer("legacy-unprefixed-payload", allow_pickle=True)

    @require_run_all
    def test_send_tools_with_default_wikipedia_search_tool(self):
        tool = WikipediaSearchTool()
        executor = RemotePythonExecutor(additional_imports=[], logger=MagicMock())
        executor.run_code_raise_errors = MagicMock()
        executor.send_tools({"wikipedia_search": tool})
        assert executor.run_code_raise_errors.call_count == 2
        assert "!pip install wikipedia-api" == executor.run_code_raise_errors.call_args_list[0].args[0]
        assert "class WikipediaSearchTool(Tool)" in executor.run_code_raise_errors.call_args_list[1].args[0]


class TestE2BExecutorUnit:
    def test_e2b_executor_instantiation(self):
        logger = MagicMock()
        with patch("e2b_code_interpreter.Sandbox") as mock_sandbox:
            mock_sandbox.return_value.commands.run.return_value.error = None
            mock_sandbox.return_value.run_code.return_value.error = None
            # Also set up v2 path in case Sandbox.create is used
            mock_sandbox.create.return_value.commands.run.return_value.error = None
            mock_sandbox.create.return_value.run_code.return_value.error = None
            executor = E2BExecutor(
                additional_imports=[], logger=logger, api_key="dummy-api-key", template="dummy-template-id", timeout=60
            )
        assert isinstance(executor, E2BExecutor)
        assert executor.logger == logger
        # Support both e2b v1 (Sandbox(...)) and v2 (Sandbox.create(...))
        if mock_sandbox.create.called:
            sandbox_obj = mock_sandbox.create.return_value
            called_ctor = mock_sandbox.create
        else:
            sandbox_obj = mock_sandbox.return_value
            called_ctor = mock_sandbox
        assert executor.sandbox == sandbox_obj
        assert called_ctor.call_count == 1
        assert called_ctor.call_args.kwargs == {
            "api_key": "dummy-api-key",
            "template": "dummy-template-id",
            "timeout": 60,
        }

    def test_cleanup(self):
        """Test that the cleanup method properly shuts down the sandbox"""
        logger = MagicMock()
        with patch("e2b_code_interpreter.Sandbox") as mock_sandbox:
            # Setup mock
            mock_sandbox.return_value.kill = MagicMock()
            # Also set up v2 path in case Sandbox.create is used
            mock_sandbox.create.return_value.kill = MagicMock()

            # Create executor
            executor = E2BExecutor(additional_imports=[], logger=logger, api_key="dummy-api-key")

            # Call cleanup
            executor.cleanup()

            # Verify sandbox was killed
            if mock_sandbox.create.called:
                mock_sandbox.create.return_value.kill.assert_called_once()
            else:
                mock_sandbox.return_value.kill.assert_called_once()
            assert logger.log.call_count >= 2  # Should log start and completion messages


@pytest.fixture
def e2b_executor():
    executor = E2BExecutor(
        additional_imports=["pillow", "numpy"],
        logger=AgentLogger(LogLevel.INFO, Console(force_terminal=False, file=io.StringIO())),
    )
    yield executor
    executor.cleanup()


@require_run_all
class TestE2BExecutorIntegration:
    @pytest.fixture(autouse=True)
    def set_executor(self, e2b_executor):
        self.executor = e2b_executor

    @pytest.mark.parametrize(
        "code_action, expected_result",
        [
            (
                dedent('''
                    final_answer("""This is
                    a multiline
                    final answer""")
                '''),
                "This is\na multiline\nfinal answer",
            ),
            (
                dedent("""
                    text = '''Text containing
                    final_answer(5)
                    '''
                    final_answer(text)
                """),
                "Text containing\nfinal_answer(5)\n",
            ),
            (
                dedent("""
                    num = 2
                    if num == 1:
                        final_answer("One")
                    elif num == 2:
                        final_answer("Two")
                """),
                "Two",
            ),
        ],
    )
    def test_final_answer_patterns(self, code_action, expected_result):
        self.executor.send_tools({"final_answer": FinalAnswerTool()})
        code_output = self.executor(code_action)
        assert code_output.is_final_answer is True
        assert code_output.output == expected_result

    def test_custom_final_answer(self):
        class CustomFinalAnswerTool(FinalAnswerTool):
            def forward(self, answer: str) -> str:
                return "CUSTOM" + answer

        self.executor.send_tools({"final_answer": CustomFinalAnswerTool()})
        code_action = dedent("""
            final_answer(answer="_answer")
        """)
        code_output = self.executor(code_action)
        assert code_output.is_final_answer is True
        assert code_output.output == "CUSTOM_answer"

    def test_custom_final_answer_with_custom_inputs(self):
        class CustomFinalAnswerToolWithCustomInputs(FinalAnswerTool):
            inputs = {
                "answer1": {"type": "string", "description": "First part of the answer."},
                "answer2": {"type": "string", "description": "Second part of the answer."},
            }

            def forward(self, answer1: str, answer2: str) -> str:
                return answer1 + "CUSTOM" + answer2

        self.executor.send_tools({"final_answer": CustomFinalAnswerToolWithCustomInputs()})
        code_action = dedent("""
            final_answer(
                answer1="answer1_",
                answer2="_answer2"
            )
        """)
        code_output = self.executor(code_action)
        assert code_output.is_final_answer is True
        assert code_output.output == "answer1_CUSTOM_answer2"


class TestDockerExecutorUnit:
    def test_cleanup(self):
        """Test that cleanup properly stops and removes the container"""
        logger = MagicMock()
        with (
            patch("docker.from_env") as mock_docker_client,
            patch("requests.get") as mock_get,
            patch("requests.post") as mock_post,
            patch("websocket.create_connection"),
        ):
            # Setup mocks
            mock_container = MagicMock()
            mock_container.status = "running"
            mock_container.short_id = "test123"

            mock_docker_client.return_value.containers.run.return_value = mock_container
            mock_docker_client.return_value.images.get.return_value = MagicMock()

            mock_get.return_value.status_code = 200
            mock_post.return_value.status_code = 201
            mock_post.return_value.json.return_value = {"id": "test-kernel-id"}

            # Create executor
            executor = DockerExecutor(additional_imports=[], logger=logger, build_new_image=False)

            # Call cleanup
            executor.cleanup()

            # Verify container was stopped and removed
            mock_container.stop.assert_called_once()
            mock_container.remove.assert_called_once()


class CommonDockerExecutorIntegration:
    @pytest.fixture(autouse=True)
    def set_executor(self, custom_executor):
        self.executor = custom_executor

    def test_state_persistence(self):
        """Test that variables and imports form one snippet persist in the next"""
        code_action = "import numpy as np; a = 2"
        self.executor(code_action)

        code_action = "print(np.sqrt(a))"
        code_output = self.executor(code_action)
        assert "1.41421" in code_output.logs

    def test_execute_output(self):
        """Test execution that returns a string"""
        self.executor.send_tools({"final_answer": FinalAnswerTool()})
        code_action = 'final_answer("This is the final answer")'
        code_output = self.executor(code_action)
        assert code_output.output == "This is the final answer", "Result should be 'This is the final answer'"

    def test_execute_multiline_output(self):
        """Test execution that returns a string"""
        self.executor.send_tools({"final_answer": FinalAnswerTool()})
        code_action = 'result = "This is the final answer"\nfinal_answer(result)'
        code_output = self.executor(code_action)
        assert code_output.output == "This is the final answer", "Result should be 'This is the final answer'"

    def test_execute_image_output(self):
        """Test execution that returns a base64 image"""
        self.executor.send_tools({"final_answer": FinalAnswerTool()})
        code_action = dedent("""
            import base64
            from PIL import Image
            from io import BytesIO
            image = Image.new("RGB", (10, 10), (255, 0, 0))
            final_answer(image)
        """)
        code_output = self.executor(code_action)
        assert isinstance(code_output.output, PIL.Image.Image), "Result should be a PIL Image"

    def test_syntax_error_handling(self):
        """Test handling of syntax errors"""
        code_action = 'print("Missing Parenthesis'  # Syntax error
        with pytest.raises(AgentError) as exception_info:
            self.executor(code_action)
        assert "SyntaxError" in str(exception_info.value), "Should raise a syntax error"

    @pytest.mark.parametrize(
        "code_action, expected_result",
        [
            (
                dedent('''
                    final_answer("""This is
                    a multiline
                    final answer""")
                '''),
                "This is\na multiline\nfinal answer",
            ),
            (
                dedent("""
                    text = '''Text containing
                    final_answer(5)
                    '''
                    final_answer(text)
                """),
                "Text containing\nfinal_answer(5)\n",
            ),
            (
                dedent("""
                    num = 2
                    if num == 1:
                        final_answer("One")
                    elif num == 2:
                        final_answer("Two")
                """),
                "Two",
            ),
        ],
    )
    def test_final_answer_patterns(self, code_action, expected_result):
        self.executor.send_tools({"final_answer": FinalAnswerTool()})
        code_output = self.executor(code_action)
        assert code_output.is_final_answer is True
        assert code_output.output == expected_result

    def test_custom_final_answer(self):
        class CustomFinalAnswerTool(FinalAnswerTool):
            def forward(self, answer: str) -> str:
                return "CUSTOM" + answer

        self.executor.send_tools({"final_answer": CustomFinalAnswerTool()})
        code_action = dedent("""
            final_answer(answer="_answer")
        """)
        code_output = self.executor(code_action)
        assert code_output.is_final_answer is True
        assert code_output.output == "CUSTOM_answer"

    def test_custom_final_answer_with_custom_inputs(self):
        class CustomFinalAnswerToolWithCustomInputs(FinalAnswerTool):
            inputs = {
                "answer1": {"type": "string", "description": "First part of the answer."},
                "answer2": {"type": "string", "description": "Second part of the answer."},
            }

            def forward(self, answer1: str, answer2: str) -> str:
                return answer1 + "CUSTOM" + answer2

        self.executor.send_tools({"final_answer": CustomFinalAnswerToolWithCustomInputs()})
        code_action = dedent("""
            final_answer(
                answer1="answer1_",
                answer2="_answer2"
            )
        """)
        code_output = self.executor(code_action)
        assert code_output.is_final_answer is True
        assert code_output.output == "answer1_CUSTOM_answer2"


@require_run_all
class TestDockerExecutorIntegration(CommonDockerExecutorIntegration):
    @pytest.fixture
    def custom_executor(self):
        executor = DockerExecutor(
            additional_imports=["pillow", "numpy"],
            logger=AgentLogger(LogLevel.INFO, Console(force_terminal=False, file=io.StringIO())),
        )
        yield executor
        executor.delete()

    def test_initialization(self):
        """Check if DockerExecutor initializes without errors"""
        assert self.executor.container is not None, "Container should be initialized"

    def test_cleanup_on_deletion(self):
        """Test if Docker container stops and removes on deletion"""
        container_id = self.executor.container.id
        self.executor.delete()  # Trigger cleanup

        client = docker.from_env()
        containers = [c.id for c in client.containers.list(all=True)]
        assert container_id not in containers, "Container should be removed"


@require_run_all
class TestModalExecutorIntegration(CommonDockerExecutorIntegration):
    @pytest.fixture
    def custom_executor(self):
        executor = ModalExecutor(
            additional_imports=["pillow", "numpy"],
            logger=AgentLogger(LogLevel.INFO, Console(force_terminal=False, file=io.StringIO())),
        )
        yield executor
        executor.delete()


class TestModalExecutorUnit:
    @patch("smolagents.remote_executors._websocket_run_code_raise_errors")
    @patch("requests.post")
    @patch("requests.get")
    @patch("websocket.create_connection")
    @patch("modal.App.lookup")
    @patch("modal.Sandbox.create")
    def test_sandbox_lifecycle(
        self, mock_sandbox_create, mock_app_lookup, mock_create_connection, mock_get, mock_post, mock_run_code_raises
    ):
        """Test that sandbox is created with the correct kwargs and cleaned up correctly."""
        modal = pytest.importorskip("modal")
        port = 8889

        logger = MagicMock()
        mock_sandbox = MagicMock()
        tunnel_mock = MagicMock()
        tunnel_mock.host = "r4234.modal.host"
        mock_sandbox.tunnels.return_value = {port: tunnel_mock}

        mock_get.return_value.status_code = 200
        mock_post.return_value.status_code = 201
        mock_post.return_value.json.return_value = {"id": "test-kernel-id"}
        mock_run_code_raises.return_value = CodeOutput(output="3", logs="", is_final_answer=False)
        mock_sandbox_create.return_value = mock_sandbox

        executor = ModalExecutor(
            additional_imports=[],
            logger=logger,
            app_name="my-custom-app-name",
            port=port,
            create_kwargs={
                "secrets": [modal.Secret.from_dict({"MY_SECRET": "ABC"})],
                "timeout": 100,
                "cpu": 2,
            },
        )

        create_call = mock_sandbox_create.mock_calls[0]
        assert create_call.args == (
            "jupyter",
            "kernelgateway",
            "--KernelGatewayApp.ip=0.0.0.0",
            f"--KernelGatewayApp.port={port}",
        )
        assert create_call.kwargs["timeout"] == 100
        assert create_call.kwargs["cpu"] == 2
        assert len(create_call.kwargs["secrets"]) == 2
        mock_app_lookup.assert_called_with("my-custom-app-name", create_if_missing=True)

        executor.run_code_raise_errors("1 + 2")
        executor.cleanup()
        mock_sandbox.terminate.assert_called()


class TestBlaxelExecutorUnit:
    def test_blaxel_executor_instantiation_without_blaxel_sdk(self):
        """Test that BlaxelExecutor raises appropriate error when blaxel SDK is not installed."""
        logger = MagicMock()
        with patch.dict("sys.modules", {"blaxel.core": None}):
            with pytest.raises(ModuleNotFoundError) as excinfo:
                BlaxelExecutor(additional_imports=[], logger=logger)
            assert "Please install 'blaxel' extra" in str(excinfo.value)

    @patch("smolagents.remote_executors._create_kernel_http")
    @patch("blaxel.core.SandboxInstance")
    @patch("blaxel.core.settings")
    def test_blaxel_executor_instantiation_with_blaxel_sdk(
        self, mock_settings, mock_sandbox_instance, mock_create_kernel
    ):
        """Test BlaxelExecutor instantiation with mocked Blaxel SDK."""

        # patch manually for Python 3.10 compatibility
        from unittest.mock import patch

        mod = importlib.import_module("blaxel.core.client.api.compute")
        patcher = patch.object(mod, "create_sandbox")
        mock_create_sandbox = patcher.start()

        logger = MagicMock()
        mock_settings.headers = {}

        # Mock sandbox response
        mock_response = MagicMock()
        mock_create_sandbox.sync.return_value = mock_response

        # Mock SandboxInstance
        mock_sandbox = MagicMock()
        mock_metadata = MagicMock()
        mock_metadata.url = "https://test-sandbox.bl.run"
        mock_sandbox.metadata = mock_metadata
        mock_sandbox_instance.return_value = mock_sandbox

        # Mock kernel creation
        mock_create_kernel.return_value = "kernel-123"

        executor = BlaxelExecutor(additional_imports=[], logger=logger)

        patcher.stop()

        assert executor.sandbox_name.startswith("smolagent-executor-")
        assert executor.image == "blaxel/jupyter-notebook"
        assert executor.memory == 4096
        assert executor.region is None

    @patch("smolagents.remote_executors.BlaxelExecutor.install_packages")
    @patch("smolagents.remote_executors._create_kernel_http")
    @patch("blaxel.core.SandboxInstance")
    @patch("blaxel.core.settings")
    def test_blaxel_executor_custom_parameters(
        self, mock_settings, mock_sandbox_instance, mock_create_kernel, mock_install_packages
    ):
        """Test BlaxelExecutor with custom parameters."""
        logger = MagicMock()
        mock_settings.headers = {}
        mock_install_packages.return_value = ["numpy"]

        # Mock sandbox response
        mock_response = MagicMock()

        # patch manually for Python 3.10 compatibility
        mod = importlib.import_module("blaxel.core.client.api.compute")
        create_sandbox_patcher = patch.object(mod, "create_sandbox")
        mock_create_sandbox = create_sandbox_patcher.start()
        mock_create_sandbox.sync.return_value = mock_response

        # Mock SandboxInstance
        mock_sandbox = MagicMock()
        mock_metadata = MagicMock()
        mock_metadata.url = "https://test-sandbox.us-was-1.bl.run"
        mock_sandbox.metadata = mock_metadata
        mock_sandbox_instance.return_value = mock_sandbox

        # Mock kernel creation
        mock_create_kernel.return_value = "kernel-123"

        executor = BlaxelExecutor(
            additional_imports=["numpy"],
            logger=logger,
            sandbox_name="test-sandbox",
            image="custom-image:latest",
            memory=8192,
            region="us-was-1",
        )

        create_sandbox_patcher.stop()

        assert executor.sandbox_name == "test-sandbox"
        assert executor.image == "custom-image:latest"
        assert executor.memory == 8192
        assert executor.region == "us-was-1"
        assert mock_install_packages.called

    @patch("smolagents.remote_executors._create_kernel_http")
    @patch("blaxel.core.SandboxInstance")
    @patch("blaxel.core.settings")
    def test_blaxel_executor_cleanup(self, mock_settings, mock_sandbox_instance, mock_create_kernel):
        """Test BlaxelExecutor cleanup method."""

        # patch manually for Python 3.10 compatibility
        from unittest.mock import patch

        mod = importlib.import_module("blaxel.core.client.api.compute")
        create_sandbox_patcher = patch.object(mod, "create_sandbox")
        mock_create_sandbox = create_sandbox_patcher.start()
        delete_sandbox_patcher = patch.object(mod, "delete_sandbox")
        mock_delete_sandbox = delete_sandbox_patcher.start()

        logger = MagicMock()
        mock_settings.headers = {}

        # Mock sandbox response
        mock_response = MagicMock()
        mock_create_sandbox.sync.return_value = mock_response

        # Mock SandboxInstance
        mock_sandbox = MagicMock()
        mock_metadata = MagicMock()
        mock_metadata.url = "https://test-sandbox.bl.run"
        mock_sandbox.metadata = mock_metadata
        mock_sandbox_instance.return_value = mock_sandbox

        # Mock kernel creation
        mock_create_kernel.return_value = "kernel-123"

        executor = BlaxelExecutor(additional_imports=[], logger=logger)

        # Test cleanup
        executor.cleanup()
        create_sandbox_patcher.stop()
        delete_sandbox_patcher.stop()

        # Verify that delete_sandbox.sync was called
        assert mock_delete_sandbox.sync.called
        # Verify sandbox reference was cleaned up
        assert not hasattr(executor, "sandbox")


class TestAmberExecutorUnit:
    @pytest.fixture
    def amber_client(self, monkeypatch):
        factory = MagicMock()
        monkeypatch.setitem(sys.modules, "amber_sdk", SimpleNamespace(AmberClient=factory))
        sandbox = factory.return_value.create.return_value
        sandbox.info.raw = {"network": "none"}
        sandbox.exec.return_value = SimpleNamespace(ok=True, stdout=b'{"output":null,"logs":""}')
        return factory

    def test_missing_sdk(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "amber_sdk", None)
        with pytest.raises(ModuleNotFoundError, match=r"pip install 'smolagents\[amber\]'"):
            AmberExecutor([], MagicMock())

    def test_package_install_uses_arguments_and_cleanup_is_idempotent(self, amber_client):
        client = amber_client.return_value
        sandbox = client.create.return_value
        executor = AmberExecutor(
            ["example==1.0"],
            MagicMock(),
            api_key="test-key",
            site_url="https://amber.example",
            size="s",
            template="test-template",
            ttl_seconds=120,
            timeout=7,
        )
        try:
            amber_client.assert_called_once_with(
                api_key="test-key", site_url="https://amber.example", timeout=7, browser_login=False
            )
            assert client.create.call_args.kwargs == {
                "size": "s",
                "name": executor._directory.rsplit("/", 1)[-1],
                "template": "test-template",
                "network": "public",
                "ttl_seconds": 120,
            }
            sandbox.lease_heartbeat.assert_called_once_with(120)
            sandbox.lease_heartbeat.return_value.__enter__.assert_called_once()
            command = sandbox.exec.call_args.args[0]
            assert command[:4] == ["python3", "-m", "pip", "install"]
            assert command[-2:] == ["--", "example==1.0"]
            assert executor.installed_packages == ["example==1.0"]
        finally:
            executor.cleanup()
            executor.cleanup()
        sandbox.delete.assert_called_once()
        client.close.assert_called_once()
        client.assert_has_calls(
            [
                call.create().lease_heartbeat().__exit__(sandbox.lease_heartbeat.return_value, None, None, None),
                call.create().delete(),
                call.close(),
            ]
        )

    def test_allowlist_rejected_before_provisioning(self, amber_client):
        with pytest.raises(ValueError, match="does not support allow_hosts"):
            AmberExecutor([], MagicMock(), allow_hosts=["example.org"])
        amber_client.assert_not_called()

    def test_zero_egress_rejected_before_provisioning(self, amber_client):
        with pytest.raises(ValueError, match="does not support full zero-egress isolation"):
            AmberExecutor([], MagicMock(), network="none")
        amber_client.assert_not_called()

    def test_restricted_egress_must_be_confirmed_before_running_commands(self, amber_client):
        client = amber_client.return_value
        sandbox = client.create.return_value
        sandbox.info.raw = {"network": "public"}
        with pytest.raises(AgentError, match="did not confirm restricted egress"):
            AmberExecutor([], MagicMock(), network=None)
        assert client.create.call_args.kwargs["network"] is None
        sandbox.exec.assert_not_called()
        sandbox.delete.assert_called_once()
        client.close.assert_called_once()

    def test_cleanup_when_an_executor_is_collected(self, amber_client):
        client = amber_client.return_value
        executor = AmberExecutor([], MagicMock())
        del executor
        gc.collect()
        client.create.return_value.delete.assert_called_once()
        client.close.assert_called_once()

    def test_cleanup_closes_client_when_delete_fails(self, amber_client):
        client = amber_client.return_value
        sandbox = client.create.return_value
        sandbox.delete.side_effect = RuntimeError("private transport detail")
        logger = MagicMock()
        with AmberExecutor([], logger):
            pass
        sandbox.delete.assert_called_once()
        client.close.assert_called_once()
        logger.log_error.assert_called_once_with("Could not delete the Amber sandbox.")

    def test_setup_failure_deletes_sandbox_and_closes_client(self, amber_client):
        client = amber_client.return_value
        sandbox = client.create.return_value
        sandbox.exec.side_effect = RuntimeError("secret host details")
        with pytest.raises(AgentError, match="Communication with the Amber sandbox failed") as error:
            AmberExecutor([], MagicMock())
        assert "secret host details" not in str(error.value)
        sandbox.lease_heartbeat.assert_called_once_with(3600)
        sandbox.lease_heartbeat.return_value.__enter__.assert_called_once()
        client.assert_has_calls(
            [
                call.create().lease_heartbeat().__exit__(sandbox.lease_heartbeat.return_value, None, None, None),
                call.create().delete(),
                call.close(),
            ]
        )

    def test_heartbeat_start_failure_releases_the_sandbox(self, amber_client):
        client = amber_client.return_value
        sandbox = client.create.return_value
        sandbox.lease_heartbeat.return_value.__enter__.side_effect = RuntimeError("private transport detail")

        with pytest.raises(RuntimeError, match="Could not initialize AmberExecutor") as error:
            AmberExecutor([], MagicMock())
        assert "private transport detail" not in str(error.value)
        sandbox.exec_detached.assert_not_called()
        client.assert_has_calls([call.create().delete(), call.close()])

    def test_lost_create_reply_recovers_named_sandbox(self, amber_client):
        client = amber_client.return_value
        client.create.side_effect = ConnectionError("lost reply")
        client.list.return_value = [SimpleNamespace(id="created-box")]
        with pytest.raises(RuntimeError, match="Could not initialize AmberExecutor"):
            AmberExecutor([], MagicMock())
        client.list.assert_called_once_with(name=client.create.call_args.kwargs["name"])
        client.delete.assert_called_once_with("created-box")
        client.close.assert_called_once()

    def test_state_variables_tools_logs_and_errors(self, amber_client):
        client = amber_client.return_value
        sandbox = client.create.return_value
        process = None
        directory = None

        def start(argv):
            nonlocal process, directory
            directory = Path(argv[3])
            process = subprocess.Popen([sys.executable, "-S", *argv[1:]])

        def execute(argv, stdin, timeout):
            assert argv[2] != "pip", "Restricted egress tried to install packages"
            result = subprocess.run(
                [sys.executable, *argv[1:]],
                input=stdin.encode() if stdin else b"",
                capture_output=True,
                timeout=timeout,
            )
            return SimpleNamespace(ok=result.returncode == 0, stdout=result.stdout)

        sandbox.exec_detached.side_effect = start
        sandbox.exec.side_effect = execute
        try:
            with pytest.raises(RuntimeError, match="exit the context"):
                with AmberExecutor(["preinstalled"], MagicMock(), network=None) as executor:
                    assert executor.installed_packages == []
                    assert executor("count = 40") == CodeOutput(None, "", False)
                    assert executor("count += 2\nprint('ready')\ncount") == CodeOutput("42", "ready\n", False)
                    with pytest.raises(AgentError, match="ValueError: bad cell"):
                        executor("raise ValueError('bad cell')")
                    executor.send_variables({"values": (2, 5)})
                    original_source = getattr(FinalAnswerTool.forward, "__source__", None)
                    executor.send_tools({"final_answer": FinalAnswerTool()})
                    assert getattr(FinalAnswerTool.forward, "__source__", None) == original_source
                    answer = executor("final_answer((count + sum(values), b'ok'))")
                    assert answer == CodeOutput((49, b"ok"), "", True)
                    assert "This content has been truncated" in executor("print('x' * 60_000)").logs
                    raise RuntimeError("exit the context")
        finally:
            if process is not None:
                process.terminate()
                process.wait(timeout=5)
            if directory is not None:
                shutil.rmtree(directory)
        sandbox.delete.assert_called_once()
        client.close.assert_called_once()
