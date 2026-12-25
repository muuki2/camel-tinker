"""Offline end-to-end: a real CAMEL ChatAgent with a tool, recorded, turned into data."""

from pathlib import Path

import pytest

from camel_tinker import TrainConfig, TrajectoryRecorder, build_conversations, train
from camel_tinker import backend as backend_module
from camel_tinker.backend import TokenizerTokenCounter, create_tinker_model
from camel_tinker.rendering import SAMPLED_KEY

from .agent_helpers import (
    NATIVE_FINAL,
    NATIVE_TOOL_CALL,
    OPENAI_FINAL,
    OPENAI_TOOL_CALL,
    QUESTION,
    SYSTEM_PROMPT,
    make_agent,
)
from .fakes import (
    BASE_MODELS,
    FakeSamplingClient,
    FakeServiceClient,
    ScriptedOpenAI,
    make_renderer,
)

CHECKPOINT = "tinker://run-1/sampler_weights/base"
BASE_MODEL = BASE_MODELS["qwen3"]


def native_backend(recorder: TrajectoryRecorder):
    return create_tinker_model(
        CHECKPOINT,
        base_model=BASE_MODEL,
        sampling_client=FakeSamplingClient([NATIVE_TOOL_CALL, NATIVE_FINAL]),
        recorder=recorder,
    )


def openai_backend(recorder: TrajectoryRecorder, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    script = [OPENAI_TOOL_CALL, OPENAI_FINAL]
    monkeypatch.setattr(backend_module, "OpenAI", lambda **kw: ScriptedOpenAI(script, **kw))
    monkeypatch.setattr(
        backend_module, "AsyncOpenAI", lambda **kw: ScriptedOpenAI(script, is_async=True, **kw)
    )
    # CAMEL's default counter for this transport would download a tiktoken encoding.
    counter = TokenizerTokenCounter(make_renderer().tokenizer)
    return create_tinker_model(
        CHECKPOINT, transport="openai", recorder=recorder, token_counter=counter
    )


@pytest.mark.parametrize("transport", ["native", "openai"])
def test_agent_with_tool_is_recorded_and_becomes_a_dataset(
    transport: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = TrajectoryRecorder(tmp_path / "trajectories.jsonl", run_id="episode-1")
    model = (
        native_backend(recorder) if transport == "native" else openai_backend(recorder, monkeypatch)
    )

    with recorder.tag(agent_id="calculator"):
        response = make_agent(model).step(QUESTION)

    # The agent called the tool, got 5 back, and answered.
    assert response.msgs[0].content == "The answer is 5."
    (tool_call,) = response.info["tool_calls"]
    assert (tool_call.tool_name, tool_call.args, tool_call.result) == ("add", {"a": 2, "b": 3}, 5)

    (conversation,) = build_conversations(recorder.path)
    assert (conversation.run_id, conversation.agent_id) == ("episode-1", "calculator")
    assert conversation.tools is not None
    assert conversation.tools[0]["function"]["name"] == "add"

    system, user, call, result, final = conversation.messages
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user == {"role": "user", "content": QUESTION}
    assert call["tool_calls"][0]["function"]["name"] == "add"
    assert call["trainable"] is True
    assert result["role"] == "tool"
    assert result["content"] == "5"
    assert result["tool_call_id"] == call["tool_calls"][0]["id"]
    assert final["content"] == "The answer is 5."
    assert final["trainable"] is True

    if transport == "native":
        # Reasoning CAMEL dropped from its history is restored, and the sampled
        # tokens are attached for exact training.
        assert call["reasoning_content"] == "I should call add."
        assert final["reasoning_content"] == "The tool returned 5."
        assert SAMPLED_KEY in call
        assert SAMPLED_KEY in final
    else:
        assert SAMPLED_KEY not in call

    # The dataset trains: two examples, one per assistant turn.
    result_ = train(
        [conversation],
        TrainConfig(base_model=BASE_MODEL, max_train_tokens=100_000, batch_size=2),
        service_client=FakeServiceClient(),
    )
    assert result_.plan.num_train_examples == 2
    # The native records have the prompt of each call, so training can compare.
    assert result_.plan.num_exact_examples == (2 if transport == "native" else 0)
    assert result_.plan.num_prompt_mismatches == 0
    assert result_.sampler_path is not None
