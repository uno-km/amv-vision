"""The engine that the user names is the one that runs."""

import os

import pytest

from amv_vision.errors import RuntimeNotFoundError, SubprocessRuntimeError
from amv_vision.vlm.runtime.resolver import resolve_llama_cli
from amv_vision.vlm.runtime.subprocess import SubprocessVLMRuntime

pytest.importorskip("amv_llamacpp")
from amv_llamacpp import LlamaRuntime


def engine(folder, name="llama-cli"):
    folder.mkdir()
    file = folder / name
    file.write_bytes(b"\x7fELF")
    file.chmod(0o755)
    return file


@pytest.fixture(autouse=True)
def installed(tmp_path, monkeypatch):
    other = engine(tmp_path / "installed")
    monkeypatch.setattr(LlamaRuntime, "get_binary_path", lambda self, name: (self.bin_dir / name) if (self.bin_dir / name).is_file() else other)


@pytest.mark.parametrize("way", ["argument", "environment"])
def test_named_engine_comes_first(tmp_path, way):
    own = engine(tmp_path / "own")
    info = resolve_llama_cli(str(own)) if way == "argument" else resolve_llama_cli(env={"TERMUX_VISION_LLAMA_CLI": str(own)})
    assert os.path.realpath(info.executable) == os.path.realpath(own)
    vlm = SubprocessVLMRuntime.__new__(SubprocessVLMRuntime)
    vlm.executable, vlm.own_engine = info.executable, True
    assert os.path.realpath(vlm._llama_runtime(LlamaRuntime).bin_dir / "llama-cli") == os.path.realpath(own)


def test_wrong_path_and_unusable_name_are_errors(tmp_path):
    with pytest.raises(RuntimeNotFoundError):
        resolve_llama_cli(str(tmp_path / "nothing"))
    vlm = SubprocessVLMRuntime.__new__(SubprocessVLMRuntime)
    vlm.executable, vlm.own_engine = str(engine(tmp_path / "own", "other-name")), True
    with pytest.raises(SubprocessRuntimeError):
        vlm._llama_runtime(LlamaRuntime)
