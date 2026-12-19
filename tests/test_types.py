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
import os
import tempfile
import unittest
import uuid
from pathlib import Path

import PIL.Image
import pytest

from smolagents.agent_types import AgentAudio, AgentImage, AgentText

from .utils.markers import require_soundfile, require_torch


def get_new_path(suffix="") -> str:
    directory = tempfile.mkdtemp()
    return os.path.join(directory, str(uuid.uuid4()) + suffix)


@require_soundfile
@require_torch
class AgentAudioTests(unittest.TestCase):
    def test_from_tensor(self):
        import soundfile as sf
        import torch

        tensor = torch.rand(12, dtype=torch.float64) - 0.5
        agent_type = AgentAudio(tensor)
        path = str(agent_type.to_string())

        # Ensure that the tensor and the agent_type's tensor are the same
        self.assertTrue(torch.allclose(tensor, agent_type.to_raw(), atol=1e-4))

        del agent_type

        # Ensure the path remains even after the object deletion
        self.assertTrue(os.path.exists(path))

        # Ensure that the file contains the same value as the original tensor
        new_tensor, _ = sf.read(path)
        self.assertTrue(torch.allclose(tensor, torch.tensor(new_tensor), atol=1e-4))

    def test_from_string(self):
        import soundfile as sf
        import torch

        tensor = torch.rand(12, dtype=torch.float64) - 0.5
        path = get_new_path(suffix=".wav")
        sf.write(path, tensor, 16000)

        agent_type = AgentAudio(path)

        self.assertTrue(torch.allclose(tensor, agent_type.to_raw(), atol=1e-4))
        self.assertEqual(agent_type.to_string(), path)


@require_torch
class TestAgentImage:
    def test_from_tensor(self):
        import torch

        tensor = torch.randint(0, 256, (64, 64, 3))
        agent_type = AgentImage(tensor)
        path = str(agent_type.to_string())

        # Ensure that the tensor and the agent_type's tensor are the same
        assert torch.allclose(tensor, agent_type._tensor, atol=1e-4)

        assert isinstance(agent_type.to_raw(), PIL.Image.Image)

        # Ensure the path remains even after the object deletion
        del agent_type
        assert os.path.exists(path)

    def test_from_string(self, shared_datadir):
        path = shared_datadir / "000000039769.png"
        image = PIL.Image.open(path)
        agent_type = AgentImage(path)

        assert path.samefile(agent_type.to_string())
        assert image == agent_type.to_raw()

        # Ensure the path remains even after the object deletion
        del agent_type
        assert os.path.exists(path)

    def test_from_image(self, shared_datadir):
        path = shared_datadir / "000000039769.png"
        image = PIL.Image.open(path)
        agent_type = AgentImage(image)

        assert not path.samefile(agent_type.to_string())
        assert image == agent_type.to_raw()

        # Ensure the path remains even after the object deletion
        del agent_type
        assert os.path.exists(path)


class TestAgentImageSerializationFailure:
    """Regression tests for #3423: temp dir leak and stale _path on save failure."""

    def test_failed_save_does_not_leak_temp_dir(self):
        """When save() fails, the temp directory must be cleaned up."""
        with tempfile.TemporaryDirectory() as sandbox:
            orig_tempdir = tempfile.tempdir
            tempfile.tempdir = sandbox
            try:
                # CMYK mode cannot be saved as PNG
                img = AgentImage(PIL.Image.new("CMYK", (4, 4)))
                with unittest.TestCase().assertRaises(OSError):
                    img.to_string()
                # No temp directories should remain
                leaked = list(os.scandir(sandbox))
                assert leaked == [], f"Leaked temp entries: {[e.name for e in leaked]}"
            finally:
                tempfile.tempdir = orig_tempdir

    def test_failed_save_does_not_cache_stale_path(self):
        """After save() fails, _path must remain None so the next call re-attempts."""
        img = AgentImage(PIL.Image.new("CMYK", (4, 4)))
        with unittest.TestCase().assertRaises(OSError):
            img.to_string()
        assert img._path is None, f"_path should be None after failure, got {img._path!r}"

    def test_successful_save_still_works(self):
        """Sanity check: the happy path is unaffected by the fix."""
        img = AgentImage(PIL.Image.new("RGB", (4, 4)))
        path = img.to_string()
        assert os.path.exists(path)
        # Second call returns the cached path
        assert img.to_string() == path


@pytest.mark.parametrize("kind", ["raw_image", "tensor_image", "audio"])
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_serialization_failure_cleans_up_and_can_retry(kind, failure, tmp_path, monkeypatch):
    """After a mid-write failure, the temp dir must be removed, _path must stay
    None, and a subsequent call must succeed normally.

    Covers all three serialization branches (raw image, tensor image, audio)
    and both ordinary exceptions and BaseException subclasses.

    Co-authored with @JonnyFaeth (see PR #3425 discussion).
    """
    torch = pytest.importorskip("torch")

    def _mkdtemp_in_tmp_path():
        d = tmp_path / uuid.uuid4().hex
        d.mkdir()
        return str(d)

    monkeypatch.setattr(tempfile, "mkdtemp", _mkdtemp_in_tmp_path)

    if kind == "audio":
        sf = pytest.importorskip("soundfile")
        obj = AgentAudio(torch.zeros(16))
        target, name = sf, "write"
    elif kind == "tensor_image":
        obj = AgentImage(torch.zeros((2, 2)))
        target, name = PIL.Image.Image, "save"
    else:
        obj = AgentImage(PIL.Image.new("RGB", (2, 2)))
        target, name = PIL.Image.Image, "save"

    original = getattr(target, name)

    def partial_write(*args, **kwargs):
        path = args[0] if kind == "audio" else args[1]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"partial")
        raise failure("injected after partial write")

    # Phase 1: failure must clean up temp dir and leave _path as None
    monkeypatch.setattr(target, name, partial_write)
    with pytest.raises(failure, match="injected"):
        obj.to_string()
    assert obj._path is None
    assert list(tmp_path.iterdir()) == [], "temp directory was not cleaned up"

    # Phase 2: recovery — same object must serialize successfully
    monkeypatch.setattr(target, name, original)
    path = obj.to_string()
    assert Path(path).is_file()
    assert obj.to_string() == path  # cached on second call


class AgentTextTests(unittest.TestCase):
    def test_from_string(self):
        string = "Hey!"
        agent_type = AgentText(string)

        self.assertEqual(string, agent_type.to_string())
        self.assertEqual(string, agent_type.to_raw())
