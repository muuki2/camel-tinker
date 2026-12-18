import json
import logging
from pathlib import Path
from typing import Any

import pytest

from camel_tinker.dataset import (
    Conversation,
    build_conversations,
    load_conversations,
    load_records,
    save_conversations,
)
from camel_tinker.native import TinkerChatClient
from camel_tinker.recorder import TrajectoryRecorder
from camel_tinker.rendering import SAMPLED_KEY, conversation_to_examples

from .fakes import FakeSamplingClient, ScriptedOpenAI, decode, fake_renderer

TOOLS = [
    {
        "type": "function",
        "function": {"name": "add", "parameters": {"type": "object", "properties": {}}},
    }
]
SYSTEM = {"role": "system", "content": "You are a calculator. SECRET HINT: use add."}
USER = {"role": "user", "content": "What is 2+3?"}
CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
}
TOOL_RESULT = {"role": "tool", "content": "5", "tool_call_id": "call_1"}
# What the server returns, and what CAMEL later sends back as history.
RESPONSE_CALL = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "Use the tool.",
    "tool_calls": [CALL],
}
HISTORY_CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{**CALL, "function": {"name": "add", "arguments": '{"a":2,"b":3}'}}],
}
RESPONSE_FINAL = {"role": "assistant", "content": "The answer is 5."}


def record_episode(recorder: TrajectoryRecorder, agent: str, run: str | None = None) -> None:
    """Record the two calls a CAMEL agent makes for one tool-using question."""
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_CALL, RESPONSE_FINAL]), transport="openai")
    with recorder.tag(agent_id=agent, run_id=run):
        client.chat.completions.create(model="m", messages=[SYSTEM, USER], tools=TOOLS)
        client.chat.completions.create(
            model="m", messages=[SYSTEM, USER, HISTORY_CALL, TOOL_RESULT], tools=TOOLS
        )


@pytest.fixture
def recorder(tmp_path: Path) -> TrajectoryRecorder:
    return TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run-a")


def test_one_conversation_per_agent_per_run_with_tool_calls(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    record_episode(recorder, "checker")
    record_episode(recorder, "solver", run="run-b")

    conversations = build_conversations(recorder.path)
    assert [(c.run_id, c.agent_id) for c in conversations] == [
        ("run-a", "solver"),
        ("run-a", "checker"),
        ("run-b", "solver"),
    ]
    conversation = conversations[0]
    assert conversation.tools == TOOLS
    roles = [m["role"] for m in conversation.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assistant_call, tool, final = conversation.messages[2:]
    assert assistant_call["tool_calls"][0]["function"]["name"] == "add"
    assert tool == TOOL_RESULT
    assert final["content"] == "The answer is 5."
    assert conversation.num_trainable_turns == 2
    assert len(conversation.metadata["record_ids"]) == 2
    assert conversation.metadata["transports"] == ["openai"]


def test_reasoning_dropped_by_camel_is_restored(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    (conversation,) = build_conversations(recorder.path)
    assert conversation.messages[2]["reasoning_content"] == "Use the tool."
    assert conversation.messages[2]["trainable"] is True


def test_inline_think_blocks_become_reasoning(recorder: TrajectoryRecorder) -> None:
    final = {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n5"}
    client = recorder.wrap(ScriptedOpenAI([final]))
    client.chat.completions.create(messages=[USER])
    (conversation,) = build_conversations(recorder.path)
    assert conversation.messages[-1] == {
        "role": "assistant",
        "content": "5",
        "reasoning_content": "add them",
        "trainable": True,
    }


def test_assistant_turns_nobody_recorded_are_not_trained(recorder: TrajectoryRecorder) -> None:
    injected = {"role": "assistant", "content": "A few-shot answer written by the caller."}
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL]))
    client.chat.completions.create(messages=[SYSTEM, USER, injected, USER])
    (conversation,) = build_conversations(recorder.path)
    assert conversation.messages[2]["trainable"] is False
    assert conversation.messages[-1]["trainable"] is True
    assert conversation.num_trainable_turns == 1


def test_native_records_attach_sampled_tokens(recorder: TrajectoryRecorder) -> None:
    script = [
        '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>',
        "The answer is 5.<|im_end|>",
    ]
    native = TinkerChatClient(
        FakeSamplingClient(script),
        fake_renderer("qwen3_instruct"),
        model_name="fake/qwen3",
        base_model="fake/qwen3",
        renderer_name="qwen3_instruct",
    )
    client = recorder.wrap(native, transport="native")
    first = client.chat.completions.create(messages=[SYSTEM, USER], tools=TOOLS)
    call = first.choices[0].message.tool_calls[0]
    history = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call.id, "type": "function", "function": call.function.model_dump()}],
    }
    tool = {"role": "tool", "content": "5", "tool_call_id": call.id}
    client.chat.completions.create(messages=[SYSTEM, USER, history, tool], tools=TOOLS)

    (conversation,) = build_conversations(recorder.path)
    turns = [m for m in conversation.messages if m["role"] == "assistant"]
    assert [decode(t[SAMPLED_KEY]["token_ids"]) for t in turns] == script
    assert {t[SAMPLED_KEY]["renderer"] for t in turns} == {"qwen3_instruct"}

    examples = conversation_to_examples(
        conversation.messages,
        conversation.tools,
        fake_renderer("qwen3_instruct"),
        base_model="fake/qwen3",
        renderer_name="qwen3_instruct",
    )
    for (model_input, weights), text in zip(examples, script, strict=True):
        tokens, mask = model_input.to_ints(), weights.tolist()
        assert decode([t for t, w in zip(tokens, mask, strict=True) if w]) == text


def test_reset_history_starts_a_new_conversation(
    recorder: TrajectoryRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    record_episode(recorder, "solver")
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL]))
    with recorder.tag(agent_id="solver"):
        client.chat.completions.create(messages=[SYSTEM, {"role": "user", "content": "And 1+1?"}])
    with caplog.at_level(logging.WARNING):
        conversations = build_conversations(recorder.path)
    assert len(conversations) == 2
    assert conversations[1].messages[1]["content"] == "And 1+1?"
    assert "2 separate conversations" in caplog.text


def test_changed_tools_start_a_new_conversation(recorder: TrajectoryRecorder) -> None:
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL, RESPONSE_FINAL]))
    client.chat.completions.create(messages=[USER], tools=TOOLS)
    client.chat.completions.create(messages=[USER, RESPONSE_FINAL, USER], tools=None)
    assert len(build_conversations(recorder.path)) == 2


def test_transform_edits_a_copy_before_training(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    seen: list[list[dict[str, Any]]] = []

    def strip_hint(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen.append(messages)
        for message in messages:
            if message["role"] == "system":
                message["content"] = message["content"].replace(" SECRET HINT: use add.", "")
        return messages

    (conversation,) = build_conversations(recorder.path, transform=strip_hint)
    assert conversation.messages[0]["content"] == "You are a calculator."
    assert len(seen) == 1
    # The records on disk are untouched.
    assert "SECRET HINT" in recorder.path.read_text()


def test_transform_must_return_messages(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    with pytest.raises(TypeError, match="transform"):
        build_conversations(recorder.path, transform=lambda messages: None)  # type: ignore[arg-type,return-value]


def test_truncated_responses_are_not_trained_by_default(recorder: TrajectoryRecorder) -> None:
    sampler = FakeSamplingClient(["The answer"], stop_reason="length")
    native = TinkerChatClient(
        sampler,
        fake_renderer("qwen3_instruct"),
        model_name="m",
        base_model="fake/qwen3",
        renderer_name="qwen3_instruct",
    )
    recorder.wrap(native).chat.completions.create(messages=[USER])
    assert build_conversations(recorder.path) == []
    (conversation,) = build_conversations(recorder.path, include_truncated=True)
    assert conversation.messages[-1]["trainable"] is True


def test_failed_calls_are_skipped(recorder: TrajectoryRecorder) -> None:
    def boom(kwargs: dict) -> dict:
        raise RuntimeError("down")

    client = recorder.wrap(ScriptedOpenAI([boom]))
    with pytest.raises(RuntimeError):
        client.chat.completions.create(messages=[USER])
    record_episode(recorder, "solver")
    (conversation,) = build_conversations(recorder.path)
    assert conversation.agent_id == "solver"


def test_filters_and_loaded_records(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    record_episode(recorder, "checker")
    record_episode(recorder, "solver", run="run-b")
    records = load_records(recorder.path)
    assert len(records) == 6
    only = build_conversations(records, agent_ids=["solver"], run_ids=["run-b"])
    assert [(c.run_id, c.agent_id) for c in only] == [("run-b", "solver")]
    assert len(build_conversations([recorder.path, recorder.path])) == 3


def test_save_and_load_round_trip(recorder: TrajectoryRecorder, tmp_path: Path) -> None:
    record_episode(recorder, "solver")
    conversations = build_conversations(recorder.path)
    path = tmp_path / "out" / "conversations.jsonl"
    save_conversations(conversations, path)
    assert load_conversations(path) == conversations
    assert Conversation.from_dict(json.loads(path.read_text().splitlines()[0])) == conversations[0]


def test_invalid_jsonl_reports_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": 1}\n\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:3"):
        load_records(path)
