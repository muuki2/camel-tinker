import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from camel_tinker import backend as backend_module
from camel_tinker.backend import (
    DEFAULT_OPENAI_BASE_URL,
    TokenizerTokenCounter,
    create_tinker_model,
    is_checkpoint_path,
)
from camel_tinker.native import AsyncTinkerChatClient, TinkerChatClient
from camel_tinker.recorder import RecordingClient, TrajectoryRecorder

from .agent_helpers import (
    NATIVE_FINAL,
    NATIVE_TOOL_CALL,
    OPENAI_FINAL,
    OPENAI_TOOL_CALL,
    QUESTION,
    make_agent,
)
from .fakes import FakeSamplingClient, FakeServiceClient, ScriptedOpenAI, fake_renderer

CHECKPOINT = "tinker://run-123/sampler_weights/final"


def offline_counter() -> TokenizerTokenCounter:
    """CAMEL's default counter for the openai transport downloads a tiktoken encoding."""
    return TokenizerTokenCounter(fake_renderer().tokenizer)


def native_model(script: list[str], **kwargs: Any):
    sampler = FakeSamplingClient(script)
    model = create_tinker_model(
        CHECKPOINT,
        base_model="fake/qwen3",
        renderer_name="qwen3",
        renderer=fake_renderer("qwen3"),
        sampling_client=sampler,
        **kwargs,
    )
    return model, sampler


class OpenAIStub:
    """Replaces the OpenAI client classes in the backend module."""

    def __init__(self, script: list[dict]) -> None:
        self.script = script
        self.sync: ScriptedOpenAI | None = None
        self.async_: ScriptedOpenAI | None = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def make_sync(**kwargs: Any) -> ScriptedOpenAI:
            self.sync = ScriptedOpenAI(self.script, **kwargs)
            return self.sync

        def make_async(**kwargs: Any) -> ScriptedOpenAI:
            self.async_ = ScriptedOpenAI(self.script, is_async=True, **kwargs)
            return self.async_

        monkeypatch.setattr(backend_module, "OpenAI", make_sync)
        monkeypatch.setattr(backend_module, "AsyncOpenAI", make_async)


def test_is_checkpoint_path() -> None:
    assert is_checkpoint_path(CHECKPOINT)
    assert not is_checkpoint_path("Qwen/Qwen3-8B")


def test_native_backend_runs_a_tool_using_agent() -> None:
    model, sampler = native_model([NATIVE_TOOL_CALL, NATIVE_FINAL])
    assert isinstance(model._client, TinkerChatClient)
    assert isinstance(model._async_client, AsyncTinkerChatClient)
    assert isinstance(model.token_counter, TokenizerTokenCounter)

    response = make_agent(model).step(QUESTION)

    assert response.msgs[0].content == "The answer is 5."
    (tool_call,) = response.info["tool_calls"]
    assert tool_call.tool_name == "add"
    assert tool_call.args == {"a": 2, "b": 3}
    assert tool_call.result == 5
    assert len(sampler.calls) == 2


def test_native_backend_runs_a_tool_using_agent_async() -> None:
    model, sampler = native_model([NATIVE_TOOL_CALL, NATIVE_FINAL])
    response = asyncio.run(make_agent(model).astep(QUESTION))
    assert response.msgs[0].content == "The answer is 5."
    assert response.info["tool_calls"][0].result == 5
    assert len(sampler.calls) == 2


def test_native_backend_passes_model_config_as_request_defaults() -> None:
    model, sampler = native_model(
        ["Hi.<|im_end|>"], model_config_dict={"temperature": 0.25, "max_tokens": 99}
    )
    make_agent(model).step("Say hi.")
    params = sampler.calls[0].sampling_params
    assert (params.temperature, params.max_tokens) == (0.25, 99)


def test_native_backend_creates_a_sampling_client_for_a_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[tuple[str, str | None]] = []

    def fake_load(base_model: str, renderer_name: str | None = None):
        loaded.append((base_model, renderer_name))
        return fake_renderer("qwen3")

    monkeypatch.setattr(backend_module, "load_renderer", fake_load)
    monkeypatch.setattr(
        backend_module, "resolve_renderer_name", lambda base, name=None: name or "qwen3"
    )
    service = FakeServiceClient()
    model: Any = create_tinker_model(CHECKPOINT, service_client=service)  # type: ignore[arg-type]

    assert service.sampling_requests == [{"model_path": CHECKPOINT, "base_model": None}]
    # The base model is looked up from the checkpoint and used for the renderer.
    assert loaded == [("fake/qwen3", "qwen3")]
    assert model._client.base_model == "fake/qwen3"


def test_native_backend_samples_a_base_model_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend_module, "load_renderer", lambda *a, **k: fake_renderer("qwen3"))
    monkeypatch.setattr(backend_module, "resolve_renderer_name", lambda base, name=None: "qwen3")
    service = FakeServiceClient()
    model: Any = create_tinker_model("Qwen/Qwen3-8B", service_client=service)  # type: ignore[arg-type]
    assert service.sampling_requests == [{"model_path": None, "base_model": "Qwen/Qwen3-8B"}]
    assert model._client.base_model == "Qwen/Qwen3-8B"


def test_openai_backend_runs_a_tool_using_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.delenv("TINKER_OPENAI_BASE_URL", raising=False)
    stub = OpenAIStub([OPENAI_TOOL_CALL, OPENAI_FINAL])
    stub.install(monkeypatch)

    model = create_tinker_model(CHECKPOINT, transport="openai", token_counter=offline_counter())
    response = make_agent(model).step(QUESTION)

    assert response.msgs[0].content == "The answer is 5."
    assert response.info["tool_calls"][0].result == 5
    assert stub.sync is not None
    assert stub.sync.init_kwargs["base_url"] == DEFAULT_OPENAI_BASE_URL
    assert stub.sync.init_kwargs["api_key"] == "test-key"
    first, second = stub.sync.requests
    assert first["model"] == CHECKPOINT
    assert first["tools"][0]["function"]["name"] == "add"
    assert second["messages"][-1] == {"role": "tool", "content": "5", "tool_call_id": "call_add_1"}


def test_openai_backend_runs_a_tool_using_agent_async(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    stub = OpenAIStub([OPENAI_TOOL_CALL, OPENAI_FINAL])
    stub.install(monkeypatch)
    model = create_tinker_model(CHECKPOINT, transport="openai", token_counter=offline_counter())
    response = asyncio.run(make_agent(model).astep(QUESTION))
    assert response.msgs[0].content == "The answer is 5."
    assert stub.async_ is not None
    assert len(stub.async_.requests) == 2


def test_openai_base_url_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setenv("TINKER_OPENAI_BASE_URL", "https://example.invalid/v1")
    stub = OpenAIStub([])
    stub.install(monkeypatch)
    create_tinker_model(CHECKPOINT, transport="openai")
    assert stub.sync is not None
    assert stub.sync.init_kwargs["base_url"] == "https://example.invalid/v1"
    create_tinker_model(CHECKPOINT, transport="openai", base_url="https://other.invalid/v1")
    assert stub.sync.init_kwargs["base_url"] == "https://other.invalid/v1"


def test_openai_transport_needs_the_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TINKER_API_KEY"):
        create_tinker_model(CHECKPOINT, transport="openai")


def test_recorder_wraps_both_transports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="r")
    native, _ = native_model([NATIVE_TOOL_CALL, NATIVE_FINAL], recorder=recorder, agent_id="n")
    assert isinstance(native._client, RecordingClient)
    make_agent(native).step(QUESTION)

    monkeypatch.setenv("TINKER_API_KEY", "secret-key-value")
    OpenAIStub([OPENAI_TOOL_CALL, OPENAI_FINAL]).install(monkeypatch)
    remote = create_tinker_model(
        CHECKPOINT,
        transport="openai",
        recorder=recorder,
        agent_id="o",
        token_counter=offline_counter(),
    )
    make_agent(remote).step(QUESTION)

    records = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert [(r["agent_id"], r["transport"]) for r in records] == [
        ("n", "native"),
        ("n", "native"),
        ("o", "openai"),
        ("o", "openai"),
    ]
    assert records[0]["tinker"]["renderer"] == "qwen3"
    assert records[2]["tinker"] is None
    assert "secret-key-value" not in recorder.path.read_text()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"transport": "grpc"}, "unknown transport"),
        ({"base_url": "https://x"}, "base_url"),
        ({"renderer": object()}, "renderer_name and base_model"),
        ({"timeout": 0}, "timeout"),
        ({"default_max_tokens": 0}, "default_max_tokens"),
    ],
)
def test_invalid_native_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        create_tinker_model(CHECKPOINT, sampling_client=FakeSamplingClient([]), **kwargs)


def test_native_only_arguments_are_rejected_for_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "k")
    with pytest.raises(ValueError, match="native"):
        create_tinker_model(CHECKPOINT, transport="openai", sampling_client=FakeSamplingClient([]))


def test_tokenizer_token_counter() -> None:
    counter = TokenizerTokenCounter(fake_renderer().tokenizer, per_message_overhead=4)
    assert counter.decode(counter.encode("héllo")) == "héllo"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "abc"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "add", "arguments": "{}"}}],
        },
        {"role": "user", "content": [{"type": "text", "text": "de"}]},
    ]
    assert counter.count_tokens_from_messages(messages) == (4 + 3) + (4 + 3 + 2) + (4 + 2)


def test_native_backend_passes_the_timeout_to_its_clients() -> None:
    model: Any = create_tinker_model(
        CHECKPOINT,
        base_model="fake/qwen3",
        renderer_name="qwen3",
        renderer=fake_renderer("qwen3"),
        sampling_client=FakeSamplingClient([]),
        timeout=45,
    )
    assert model._client._engine.timeout == 45
    assert model._async_client._engine.timeout == 45
