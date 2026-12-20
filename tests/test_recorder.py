import asyncio
import json
import logging
import threading
from pathlib import Path

import pytest
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool
from pydantic import BaseModel

from camel_tinker.backend import create_tinker_model
from camel_tinker.native import TinkerChatClient
from camel_tinker.recorder import (
    DEFAULT_AGENT_ID,
    RECORD_SCHEMA_VERSION,
    AsyncRecordingClient,
    RecordingClient,
    TrajectoryRecorder,
)

from .agent_helpers import NATIVE_FINAL, NATIVE_TOOL_CALL, QUESTION, SYSTEM_PROMPT, add
from .fakes import FakeSamplingClient, ScriptedOpenAI, decode, fake_renderer

ADD_TOOL = {
    "type": "function",
    "function": {"name": "add", "parameters": {"type": "object", "properties": {}}},
}
MESSAGES = [{"role": "user", "content": "What is 2+3?"}]
TOOL_CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{}"}}
    ],
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def echo(kwargs: dict) -> dict:
    """Answer with the text of the last message, so records can be checked for mix-ups."""
    return {"role": "assistant", "content": f"echo: {kwargs['messages'][-1]['content']}"}


def test_round_trip_of_a_tool_call(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run-1")
    client = recorder.wrap(ScriptedOpenAI([TOOL_CALL]), transport="openai")
    response = client.chat.completions.create(
        model="tinker://x", messages=MESSAGES, tools=[ADD_TOOL], temperature=0.3
    )
    assert response.choices[0].message.tool_calls[0].function.name == "add"

    (record,) = read(recorder.path)
    assert record["schema_version"] == RECORD_SCHEMA_VERSION
    assert record["run_id"] == "run-1"
    assert record["agent_id"] == DEFAULT_AGENT_ID
    assert record["seq"] == 0
    assert record["timestamp"].endswith("+00:00")
    assert record["transport"] == "openai"
    assert record["method"] == "chat.completions.create"
    assert record["model"] == "tinker://x"
    assert record["messages"] == MESSAGES
    assert record["tools"] == [ADD_TOOL]
    assert record["params"] == {"model": "tinker://x", "temperature": 0.3}
    assert record["response"] == TOOL_CALL
    assert record["finish_reason"] == "tool_calls"
    assert record["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert record["num_choices"] == 1
    assert record["error"] is None
    assert record["tinker"] is None
    assert record["latency_s"] >= 0


def test_native_records_keep_sampled_token_ids(tmp_path: Path) -> None:
    text = "The answer is 5.<|im_end|>"
    native = TinkerChatClient(
        FakeSamplingClient([text]),
        fake_renderer("qwen3_instruct"),
        model_name="fake/qwen3",
        base_model="fake/qwen3",
        renderer_name="qwen3_instruct",
    )
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    recorder.wrap(native, transport="native").chat.completions.create(messages=MESSAGES)
    (record,) = read(recorder.path)
    assert record["response"] == {"role": "assistant", "content": "The answer is 5."}
    tinker = record["tinker"]
    assert tinker["base_model"] == "fake/qwen3"
    assert tinker["renderer"] == "qwen3_instruct"
    assert decode(tinker["completion_token_ids"]) == text
    assert tinker["termination"] == "stop_sequence"
    assert tinker["prompt_token_count"] == record["usage"]["prompt_tokens"]


def test_fixed_agent_id_and_tags(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="r0")
    shared = recorder.wrap(ScriptedOpenAI([echo] * 5))
    fixed = recorder.wrap(ScriptedOpenAI([echo]), agent_id="critic")

    shared.chat.completions.create(messages=MESSAGES)
    with recorder.tag(agent_id="planner"):
        shared.chat.completions.create(messages=MESSAGES)
        with recorder.tag(agent_id="solver", run_id="r1"):
            shared.chat.completions.create(messages=MESSAGES)
            fixed.chat.completions.create(messages=MESSAGES)  # fixed id wins over tags
        shared.chat.completions.create(messages=MESSAGES)
    new_run = recorder.new_run()
    shared.chat.completions.create(messages=MESSAGES)

    got = [(r["agent_id"], r["run_id"]) for r in read(recorder.path)]
    assert got == [
        ("default", "r0"),
        ("planner", "r0"),
        ("solver", "r1"),
        ("critic", "r1"),
        ("planner", "r0"),
        ("default", new_run),
    ]
    assert new_run != "r0"
    assert recorder.run_id == new_run


def test_errors_are_recorded_and_reraised(tmp_path: Path) -> None:
    def boom(kwargs: dict) -> dict:
        raise RuntimeError("upstream failed")

    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    client = recorder.wrap(ScriptedOpenAI([boom]))
    with pytest.raises(RuntimeError, match="upstream failed"):
        client.chat.completions.create(messages=MESSAGES)
    (record,) = read(recorder.path)
    assert record["error"] == {"type": "RuntimeError", "message": "upstream failed"}
    assert record["response"] is None


def test_streaming_is_refused_without_calling_the_model(tmp_path: Path) -> None:
    inner = ScriptedOpenAI([])
    client = TrajectoryRecorder(tmp_path / "t.jsonl").wrap(inner)
    with pytest.raises(NotImplementedError, match="stream"):
        client.chat.completions.create(messages=MESSAGES, stream=True)
    with pytest.raises(NotImplementedError, match="stream"):
        client.beta.chat.completions.stream(messages=MESSAGES)
    assert inner.requests == []


class Answer(BaseModel):
    value: int


def test_structured_output_parse_is_recorded(tmp_path: Path) -> None:
    inner = ScriptedOpenAI([])
    inner.beta = ScriptedOpenAI([{"role": "assistant", "content": '{"value": 5}'}])  # type: ignore[attr-defined]
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    client = recorder.wrap(inner)
    client.beta.chat.completions.parse(messages=MESSAGES, response_format=Answer)
    (record,) = read(recorder.path)
    assert record["method"] == "beta.chat.completions.parse"
    assert record["params"]["response_format"]["pydantic_model"] == "Answer"
    assert record["response"]["content"] == '{"value": 5}'


def test_request_headers_and_api_keys_are_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "tml-secret-value-123"
    monkeypatch.setenv("TINKER_API_KEY", secret)
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    client = recorder.wrap(ScriptedOpenAI([echo], api_key=secret))
    client.chat.completions.create(
        messages=MESSAGES, extra_headers={"Authorization": f"Bearer {secret}"}
    )
    text = recorder.path.read_text(encoding="utf-8")
    assert secret not in text
    assert "extra_headers" not in text


def test_other_attributes_pass_through(tmp_path: Path) -> None:
    inner = ScriptedOpenAI([])
    inner.models = "models-api"  # type: ignore[attr-defined]
    client = TrajectoryRecorder(tmp_path / "t.jsonl").wrap(inner)
    assert isinstance(client, RecordingClient)
    assert client.models == "models-api"
    assert client.wrapped is inner


def test_concurrent_threads_write_whole_lines_with_their_own_tags(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    n_threads, n_calls = 8, 40
    client = recorder.wrap(ScriptedOpenAI([echo] * (n_threads * n_calls)))
    # Long content makes interleaved writes detectable.
    padding = "x" * 5000

    def work(agent: str) -> None:
        with recorder.tag(agent_id=agent):
            for i in range(n_calls):
                content = f"{agent}:{i}:{padding}"
                client.chat.completions.create(messages=[{"role": "user", "content": content}])

    threads = [threading.Thread(target=work, args=(f"agent-{t}",)) for t in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    records = read(recorder.path)
    assert len(records) == n_threads * n_calls
    assert sorted(r["seq"] for r in records) == list(range(n_threads * n_calls))
    for record in records:
        sent = record["messages"][0]["content"]
        assert sent.startswith(record["agent_id"] + ":")
        assert record["response"]["content"] == f"echo: {sent}"


def test_concurrent_asyncio_tasks_keep_their_own_tags(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    n_tasks, n_calls = 20, 10
    client = recorder.wrap(
        ScriptedOpenAI([echo] * (n_tasks * n_calls), is_async=True), asynchronous=True
    )
    assert isinstance(client, AsyncRecordingClient)

    async def agent(name: str) -> None:
        with recorder.tag(agent_id=name, run_id=f"run-{name}"):
            for i in range(n_calls):
                await client.chat.completions.create(
                    messages=[{"role": "user", "content": f"{name}:{i}"}]
                )
                await asyncio.sleep(0)

    async def main() -> None:
        await asyncio.gather(*(agent(f"a{t}") for t in range(n_tasks)))

    asyncio.run(main())
    records = read(recorder.path)
    assert len(records) == n_tasks * n_calls
    for record in records:
        name = record["messages"][0]["content"].split(":")[0]
        assert record["agent_id"] == name
        assert record["run_id"] == f"run-{name}"


def test_two_recorders_on_one_file_share_a_lock(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    a, b = TrajectoryRecorder(path), TrajectoryRecorder(str(path))
    assert a._lock is b._lock


def test_a_record_after_an_incomplete_line_starts_on_a_new_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "t.jsonl"
    TrajectoryRecorder(path).wrap(ScriptedOpenAI([echo])).chat.completions.create(messages=MESSAGES)
    fragment = '{"schema_version": 1, "run_id": "run-a", "messa'
    with path.open("a", encoding="utf-8") as handle:
        handle.write(fragment)  # the writer was killed here

    # A new process continues the same file.
    client = TrajectoryRecorder(path).wrap(ScriptedOpenAI([echo, echo]))
    with caplog.at_level(logging.WARNING):
        client.chat.completions.create(messages=MESSAGES)
        client.chat.completions.create(messages=MESSAGES)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[1] == fragment
    assert [json.loads(line)["seq"] for line in (lines[0], *lines[2:])] == [0, 0, 1]
    warnings = [r for r in caplog.records if "ends with an incomplete line" in r.getMessage()]
    assert len(warnings) == 1  # only for the first record after the incomplete line


def test_n_choices_are_recorded_as_alternatives(tmp_path: Path) -> None:
    texts = ["A.<|im_end|>", "B.<|im_end|>"]
    native = TinkerChatClient(
        FakeSamplingClient(texts),
        fake_renderer("qwen3_instruct"),
        model_name="m",
        base_model="fake/qwen3",
        renderer_name="qwen3_instruct",
    )
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    recorder.wrap(native).chat.completions.create(messages=MESSAGES, n=2)
    (record,) = read(recorder.path)
    assert record["num_choices"] == 2
    assert record["response"]["content"] == "A."
    (alternative,) = record["alternatives"]
    assert alternative["response"]["content"] == "B."
    assert alternative["finish_reason"] == "stop"
    assert decode(alternative["tinker"]["completion_token_ids"]) == texts[1]


def test_single_choice_records_have_no_alternatives(tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    recorder.wrap(ScriptedOpenAI([echo])).chat.completions.create(messages=MESSAGES)
    assert read(recorder.path)[0]["alternatives"] is None


def test_tags_do_not_reach_camel_step_timeout_threads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """CAMEL runs step() in its own thread when step_timeout is set."""
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run-0")

    def model(agent_id: str | None):
        return create_tinker_model(
            "fake/qwen3",
            base_model="fake/qwen3",
            renderer_name="qwen3",
            renderer=fake_renderer("qwen3"),
            sampling_client=FakeSamplingClient([NATIVE_TOOL_CALL, NATIVE_FINAL]),
            recorder=recorder,
            agent_id=agent_id,
        )

    def agent(backend):
        return ChatAgent(
            system_message=SYSTEM_PROMPT,
            model=backend,
            tools=[FunctionTool(add)],
            step_timeout=60,
        )

    with caplog.at_level(logging.WARNING), recorder.tag(agent_id="solver"):
        agent(model(None)).step(QUESTION)
    assert {r["agent_id"] for r in read(recorder.path)} == {DEFAULT_AGENT_ID}
    assert "without a tag although tags are in use" in caplog.text

    # A fixed agent id works in any thread.
    recorder.new_run("run-1")
    agent(model("solver")).step(QUESTION)
    later = [r for r in read(recorder.path) if r["run_id"] == "run-1"]
    assert {r["agent_id"] for r in later} == {"solver"}
