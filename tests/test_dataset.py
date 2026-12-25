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
from camel_tinker.rendering import SAMPLED_KEY, conversation_to_examples, renderer_config

from .fakes import BASE_MODELS, FakeSamplingClient, ScriptedOpenAI, decode, make_renderer

# The scripts of this file have no reasoning. Thus, the renderer is the Qwen3 renderer
# that does not think. It has the tokenizer of the default test renderer.
BASE_MODEL = BASE_MODELS["qwen3_instruct"]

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
        make_renderer("qwen3_instruct"),
        model_name=BASE_MODEL,
        base_model=BASE_MODEL,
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
    config = renderer_config(make_renderer("qwen3_instruct"))
    assert [t[SAMPLED_KEY]["renderer"] for t in turns] == [config, config]
    assert {t[SAMPLED_KEY]["base_model"] for t in turns} == {BASE_MODEL}

    examples = conversation_to_examples(
        conversation.messages,
        conversation.tools,
        make_renderer("qwen3_instruct"),
        base_model=BASE_MODEL,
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
        make_renderer("qwen3_instruct"),
        model_name="m",
        base_model=BASE_MODEL,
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
    path.write_text('{"ok": 1}\nnot json\n{"ok": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad.jsonl:2"):
        load_records(path)


def test_an_incomplete_last_line_is_skipped(
    recorder: TrajectoryRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    record_episode(recorder, "solver")
    with recorder.path.open("a", encoding="utf-8") as handle:
        handle.write('{"schema_version": 1, "run_id": "run-a", "messa')  # killed mid-write
    with caplog.at_level(logging.WARNING):
        (conversation,) = build_conversations(recorder.path)
    assert conversation.num_trainable_turns == 2
    assert "incomplete last line" in caplog.text


def test_no_record_is_lost_when_a_recorder_continues_after_an_interrupted_write(
    recorder: TrajectoryRecorder,
) -> None:
    record_episode(recorder, "solver")
    with recorder.path.open("a", encoding="utf-8") as handle:
        handle.write('{"schema_version": 1, "run_id": "run-a", "messa')  # killed mid-write
    resumed = TrajectoryRecorder(recorder.path, run_id="run-b")  # a new process, same file
    record_episode(resumed, "solver")

    # The incomplete line is no longer the last line, so it is an error that names the line.
    with pytest.raises(ValueError, match=r"t.jsonl:3: invalid JSON"):
        load_records(recorder.path)
    lines = recorder.path.read_text(encoding="utf-8").splitlines()
    recorder.path.write_text("\n".join([*lines[:2], *lines[3:]]) + "\n", encoding="utf-8")
    conversations = build_conversations(recorder.path)
    assert [(c.run_id, c.num_trainable_turns) for c in conversations] == [
        ("run-a", 2),
        ("run-b", 2),
    ]


def native_client(script: list[str]) -> TinkerChatClient:
    return TinkerChatClient(
        FakeSamplingClient(script),
        make_renderer("qwen3_instruct"),
        model_name=BASE_MODEL,
        base_model=BASE_MODEL,
    )


def test_repeated_identical_prompts_are_separate_samples(recorder: TrajectoryRecorder) -> None:
    """k samples of one task by a reset agent must not overwrite each other."""
    client = recorder.wrap(
        ScriptedOpenAI([{"role": "assistant", "content": f"Paris ({i})"} for i in range(3)])
    )
    for _ in range(3):
        client.chat.completions.create(messages=[SYSTEM, USER])
    conversations = build_conversations(recorder.path)
    assert [c.messages[-1]["content"] for c in conversations] == [
        "Paris (0)",
        "Paris (1)",
        "Paris (2)",
    ]


def test_a_direct_answer_and_a_later_tool_run_stay_apart(recorder: TrajectoryRecorder) -> None:
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL, RESPONSE_CALL, RESPONSE_FINAL]))
    client.chat.completions.create(messages=[SYSTEM, USER], tools=TOOLS)  # answers directly
    client.chat.completions.create(messages=[SYSTEM, USER], tools=TOOLS)  # new agent, same task
    client.chat.completions.create(messages=[SYSTEM, USER, HISTORY_CALL, TOOL_RESULT], tools=TOOLS)
    first, second = build_conversations(recorder.path)
    assert [m["role"] for m in first.messages] == ["system", "user", "assistant"]
    assert [m["role"] for m in second.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


def test_history_must_continue_with_an_output_of_the_previous_call(
    recorder: TrajectoryRecorder,
) -> None:
    other = {"role": "assistant", "content": "Something the model never said."}
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL, RESPONSE_FINAL]))
    client.chat.completions.create(messages=[SYSTEM, USER])
    client.chat.completions.create(messages=[SYSTEM, USER, other, USER])
    assert len(build_conversations(recorder.path)) == 2


def test_a_single_string_filter_is_one_id(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    record_episode(recorder, "checker")
    assert [c.agent_id for c in build_conversations(recorder.path, agent_ids="solver")] == [
        "solver"
    ]
    assert len(build_conversations(recorder.path, run_ids="run-a")) == 2


def test_with_n_choices_the_picked_one_is_trained(recorder: TrajectoryRecorder) -> None:
    choices = ["First option.<|im_end|>", "Second option.<|im_end|>"]
    client = recorder.wrap(native_client([*choices, "Done.<|im_end|>"]), transport="native")
    client.chat.completions.create(messages=[USER], n=2)
    # The caller keeps the second choice and continues.
    picked = {"role": "assistant", "content": "Second option."}
    follow_up = {"role": "user", "content": "Go on."}
    client.chat.completions.create(messages=[USER, picked, follow_up])

    (conversation,) = build_conversations(recorder.path)
    turn = conversation.messages[1]
    assert turn["content"] == "Second option."
    assert turn["trainable"] is True
    assert decode(turn[SAMPLED_KEY]["token_ids"]) == choices[1]
    assert conversation.messages[-1]["content"] == "Done."


def test_a_final_call_with_n_choices_adds_no_turn(recorder: TrajectoryRecorder) -> None:
    client = recorder.wrap(native_client(["A.<|im_end|>", "B.<|im_end|>"]), transport="native")
    client.chat.completions.create(messages=[USER], n=2)
    assert build_conversations(recorder.path) == []


@pytest.mark.parametrize(
    "text",
    [
        '<tool_call>\n{"name": "add", "arguments": {a: 2}}\n</tool_call><|im_end|>',
        "a<|im_end|>b<|im_end|>",  # the parser refuses tokens after the end token
    ],
)
def test_malformed_outputs_are_not_trained_by_default(
    recorder: TrajectoryRecorder, text: str
) -> None:
    recorder.wrap(native_client([text])).chat.completions.create(messages=[USER], tools=TOOLS)
    assert build_conversations(recorder.path) == []
    (conversation,) = build_conversations(recorder.path, include_malformed=True)
    assert conversation.messages[-1]["trainable"] is True


def test_a_failed_save_keeps_the_file_that_was_there(
    recorder: TrajectoryRecorder, tmp_path: Path
) -> None:
    record_episode(recorder, "solver")
    (good,) = build_conversations(recorder.path)
    path = tmp_path / "conversations.jsonl"
    save_conversations([good], path)
    before = path.read_bytes()

    bad = Conversation.from_dict(good.to_dict())
    bad.metadata["note"] = {"a set cannot be written as JSON"}
    with pytest.raises(TypeError):
        save_conversations([bad, good], path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir() if p.name != "t.jsonl"] == [path.name]


def test_text_that_utf8_cannot_hold_survives_a_save(tmp_path: Path) -> None:
    conversation = Conversation(
        run_id="r",
        agent_id="a",
        messages=[
            {"role": "user", "content": "a file name: \udcff"},
            {"role": "assistant", "content": "ok"},
        ],
    )
    path = tmp_path / "conversations.jsonl"
    save_conversations([conversation], path)
    assert load_conversations(path) == [conversation]


def test_a_file_that_starts_with_a_byte_order_mark_is_read(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    text = recorder.path.read_text(encoding="utf-8")
    recorder.path.write_text(text, encoding="utf-8-sig")  # as some editors save it
    assert len(load_records(recorder.path)) == 2
    assert len(build_conversations(recorder.path)) == 1


def test_a_turn_that_is_not_text_does_not_stop_the_other_conversations(
    recorder: TrajectoryRecorder,
) -> None:
    record_episode(recorder, "solver")
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL, RESPONSE_FINAL]), transport="openai")
    refusal = {"role": "assistant", "content": [{"type": "refusal", "refusal": "No."}]}
    with recorder.tag(agent_id="other"):
        client.chat.completions.create(model="m", messages=[USER])
        client.chat.completions.create(model="m", messages=[USER, refusal, USER])

    conversations = build_conversations(recorder.path)
    # The turn that cannot be read is kept as context and is not trained.
    assert sorted(c.agent_id for c in conversations) == ["other", "other", "solver"]
    with_refusal = next(c for c in conversations if len(c.messages) == 4)
    assert with_refusal.messages[1]["trainable"] is False
    assert with_refusal.num_trainable_turns == 1


def test_records_of_a_newer_layout_are_refused(recorder: TrajectoryRecorder) -> None:
    record_episode(recorder, "solver")
    records = load_records(recorder.path)
    records[1]["schema_version"] = 2
    with pytest.raises(ValueError, match="upgrade camel-tinker"):
        build_conversations(records)


def test_conversations_share_nothing_with_the_records(recorder: TrajectoryRecorder) -> None:
    parts = [{"type": "text", "text": "What is 2+3?"}]
    client = recorder.wrap(ScriptedOpenAI([RESPONSE_FINAL]), transport="openai")
    client.chat.completions.create(model="m", messages=[{"role": "user", "content": parts}])
    records = load_records(recorder.path)
    (conversation,) = build_conversations(records)
    conversation.messages[0]["content"][0]["text"] = "edited"
    assert records[0]["messages"][0]["content"][0]["text"] == "What is 2+3?"


def test_records_without_a_sequence_number_keep_their_order() -> None:
    def record(messages: list, response: dict, timestamp: str) -> dict:
        return {
            "run_id": "r",
            "agent_id": "a",
            "timestamp": timestamp,
            "seq": None,
            "messages": messages,
            "response": response,
        }

    first = record([USER], RESPONSE_FINAL, "2026-12-20T10:00:00+00:00")
    second = record(
        [USER, RESPONSE_FINAL, USER],
        {"role": "assistant", "content": "Still 5."},
        "2026-12-20T10:00:01+00:00",
    )
    (conversation,) = build_conversations([second, first])
    assert [m["content"] for m in conversation.messages][-1] == "Still 5."
    assert conversation.num_trainable_turns == 2
