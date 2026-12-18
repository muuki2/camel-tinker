"""Run examples/minimal_loop.py end to end with fakes instead of Tinker."""

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from camel_tinker import create_tinker_model, train

from .fakes import FakeSamplingClient, FakeServiceClient, fake_renderer

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "minimal_loop.py"
RENDERER = "qwen3_instruct"


def call(name: str, a: int, b: int) -> str:
    payload = json.dumps({"name": name, "arguments": {"a": a, "b": b}})
    return f"<tool_call>\n{payload}\n</tool_call><|im_end|>"


SAMPLED_RUNS = [
    call("add", 17, 25),
    "42<|im_end|>",
    call("multiply", 12, 7),
    "84<|im_end|>",
    call("add", 3, 4),
    call("multiply", 7, 6),
    "42<|im_end|>",
    call("multiply", 250, 2),
    call("add", 250, 500),
    "750<|im_end|>",
]
SAMPLED_TUNED = [call("multiply", 13, 11), call("add", 143, 4), "147<|im_end|>"]


def load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("minimal_loop", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_minimal_loop_runs_trains_reloads_and_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = load_example()
    scripts = [SAMPLED_RUNS, SAMPLED_TUNED]
    services: list[FakeServiceClient] = []

    def fake_create(model: str, **kwargs: Any):
        kwargs.update(
            base_model="fake/qwen3",
            renderer_name=RENDERER,
            renderer=fake_renderer(RENDERER),
            sampling_client=FakeSamplingClient(scripts.pop(0)),
        )
        return create_tinker_model(model, **kwargs)

    def fake_train(conversations, config, **kwargs: Any):
        services.append(FakeServiceClient())
        config = dataclasses.replace(config, renderer_name=RENDERER)
        if not kwargs.get("dry_run"):
            kwargs["service_client"] = services[-1]
        return train(conversations, config, renderer=fake_renderer(RENDERER), **kwargs)

    monkeypatch.setattr(module, "create_tinker_model", fake_create)
    monkeypatch.setattr(module, "train", fake_train)
    monkeypatch.setenv("TINKER_API_KEY", "dummy")
    monkeypatch.setenv("TINKER_BASE_MODEL", "fake/qwen3")
    monkeypatch.setattr(sys, "argv", ["minimal_loop.py", "--train", "--out", str(tmp_path)])

    module.main()

    out = capsys.readouterr().out
    assert "[run 0] What is 17 + 25? -> '42'" in out
    assert "[run 3] What is 250 + 250 * 2? -> '750'" in out
    assert "Plan: 4 conversations" in out
    assert "Checkpoint: tinker://fake-run/sampler_weights/camel-tinker-" in out
    assert "[tuned] What is 13 * 11 + 4? -> '147'" in out
    assert (tmp_path / "trajectories.jsonl").exists()
    assert (tmp_path / "conversations.jsonl").exists()
    (client,) = services[-1].training_clients
    assert client.rank == 8
    assert scripts == []


def test_minimal_loop_requires_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_example()
    monkeypatch.delenv("TINKER_BASE_MODEL", raising=False)
    monkeypatch.setattr(sys, "argv", ["minimal_loop.py"])
    with pytest.raises(SystemExit, match="TINKER_BASE_MODEL"):
        module.main()
