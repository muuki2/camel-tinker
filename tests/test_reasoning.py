"""The backend can send the reasoning of earlier turns back to the model.

CAMEL removes the reasoning from the history. With ``send_reasoning``, the
backend puts it back. Then the prompt of a turn starts with the prompt of the
turn before it and with the tokens that the model sampled there, and training
makes the same prompts.
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool

from camel_tinker import (
    TrainConfig,
    TrajectoryRecorder,
    build_conversations,
    create_tinker_model,
    load_records,
    train,
)
from camel_tinker.backend import TokenizerTokenCounter
from camel_tinker.reasoning import AsyncReasoningClient, ReasoningClient, ReasoningMemory
from camel_tinker.recorder import RecordingClient
from camel_tinker.rendering import REASONING_SENT_KEY, conversation_to_checked_examples

from .agent_helpers import QUESTION, SYSTEM_PROMPT, add
from .fakes import (
    BASE_MODELS,
    FakeSamplingClient,
    FakeServiceClient,
    decode,
    encode,
    make_renderer,
)
from .test_render_match import CALL, CALL_2, SCRIPTS, XML_CALL, XML_CALL_2

# The renderers that have reasoning, and if they keep the reasoning of the turns
# before the last user message.
KEEPS_ALL_REASONING = {"qwen3": False, "qwen3_5": False, "qwen3_8": True, "qwen4": True}

SYSTEM = {"role": "system", "content": "You are a calculator."}
USER = {"role": "user", "content": "What is 2+3?"}


def call_message(call_id: str = "functions.add:0", **extra: Any) -> dict[str, Any]:
    function = {"name": "add", "arguments": '{"a": 2, "b": 3}'}
    call = {"id": call_id, "type": "function", "function": function}
    return {"role": "assistant", "content": "", "tool_calls": [call], **extra}


def tool_message(call_id: str = "functions.add:0") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": "5"}


# The memory ------------------------------------------------------------------


def test_the_memory_gives_a_turn_its_reasoning_in_its_conversation() -> None:
    memory = ReasoningMemory()
    memory.remember([SYSTEM, USER], call_message(reasoning_content="I should call add."))
    assert len(memory) == 1

    # CAMEL sends the turn back without the reasoning, and with other argument text.
    sent = call_message()
    sent["tool_calls"][0]["function"]["arguments"] = '{"a":2,"b":3}'
    request = [SYSTEM, USER, sent, tool_message()]
    restored = memory.restore(request)
    assert restored[2]["reasoning_content"] == "I should call add."
    assert [restored[0], restored[1], restored[3]] == [SYSTEM, USER, tool_message()]
    # The function does not change the messages of the caller.
    assert "reasoning_content" not in sent and request[2] is sent

    # The same turn in a different conversation is a different turn.
    other_user = {"role": "user", "content": "What is 2 + 3?"}
    assert "reasoning_content" not in memory.restore([SYSTEM, other_user, call_message()])[2]
    assert "reasoning_content" not in memory.restore([USER, call_message()])[1]
    # A turn with different text or different arguments is a different turn.
    changed = call_message()
    changed["tool_calls"][0]["function"]["arguments"] = '{"a": 2, "b": 4}'
    assert "reasoning_content" not in memory.restore([SYSTEM, USER, changed])[2]


def test_two_equal_turns_of_one_conversation_get_their_own_reasoning() -> None:
    memory = ReasoningMemory()
    first = [SYSTEM, USER]
    memory.remember(first, call_message(reasoning_content="The first call."))
    second = [*first, call_message(), tool_message()]
    # The model calls the same tool with the same arguments again.
    memory.remember(second, call_message("call_2", reasoning_content="I call it again."))
    restored = memory.restore([*second, call_message("call_2"), tool_message("call_2")])
    assert restored[2]["reasoning_content"] == "The first call."
    assert restored[4]["reasoning_content"] == "I call it again."


@pytest.mark.parametrize(
    "turn",
    [
        call_message(reasoning_content="The reasoning of the caller."),
        call_message(reasoning="The reasoning of the caller."),
        {"role": "assistant", "content": "<think>\nOf the caller.\n</think>\n\nFive."},
    ],
)
def test_the_memory_keeps_the_reasoning_that_a_turn_has(turn: dict[str, Any]) -> None:
    memory = ReasoningMemory()
    memory.remember([SYSTEM, USER], {**turn, "reasoning_content": "Of the model."})
    assert memory.restore([SYSTEM, USER, turn])[2] == turn


def test_a_response_without_reasoning_is_not_in_the_memory() -> None:
    memory = ReasoningMemory()
    memory.remember([SYSTEM, USER], call_message())
    memory.remember([SYSTEM, USER], call_message(reasoning_content=""))
    assert len(memory) == 0
    assert memory.restore([SYSTEM, USER, call_message()])[2] == call_message()


def test_a_full_memory_removes_the_turn_that_it_did_not_use() -> None:
    memory = ReasoningMemory(max_turns=2)
    conversations = [[{"role": "user", "content": f"Question {i}"}] for i in range(3)]
    answer = {"role": "assistant", "content": "An answer."}
    memory.remember(conversations[0], {**answer, "reasoning_content": "zero"})
    memory.remember(conversations[1], {**answer, "reasoning_content": "one"})
    # A request uses the first turn, so the second turn is the oldest.
    assert memory.restore([*conversations[0], answer])[1]["reasoning_content"] == "zero"
    memory.remember(conversations[2], {**answer, "reasoning_content": "two"})
    assert len(memory) == 2
    assert "reasoning_content" not in memory.restore([*conversations[1], answer])[1]
    assert memory.restore([*conversations[0], answer])[1]["reasoning_content"] == "zero"
    assert memory.restore([*conversations[2], answer])[1]["reasoning_content"] == "two"

    with pytest.raises(ValueError, match="max_turns"):
        ReasoningMemory(max_turns=0)


# The backend -------------------------------------------------------------------


def run_agent(renderer_name: str, tmp_path: Path, **kwargs: Any):
    """Two questions to one agent with a tool: four model calls, two of them tool calls."""
    sampler = FakeSamplingClient(SCRIPTS[renderer_name], renderer=renderer_name)
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run")
    model = create_tinker_model(
        BASE_MODELS[renderer_name],
        renderer=make_renderer(renderer_name),
        sampling_client=sampler,
        recorder=recorder,
        agent_id="calculator",
        **kwargs,
    )
    agent = ChatAgent(system_message=SYSTEM_PROMPT, model=model, tools=[FunctionTool(add)])
    assert agent.step(QUESTION).msgs[0].content == "The answer is 5."
    assert agent.step("Now add 10 to that.").msgs[0].content == "Now it is 15."
    return sampler, recorder, model


def continues(sampler: FakeSamplingClient, renderer_name: str) -> list[bool]:
    """For each call: ``True`` if the next prompt starts with its prompt and its tokens."""
    prompts = [call.prompt.to_ints() for call in sampler.calls]
    sampled = [encode(text, renderer_name) for text in SCRIPTS[renderer_name]]
    return [
        following[: len(prompt) + len(tokens)] == prompt + tokens
        for prompt, tokens, following in zip(prompts, sampled, prompts[1:], strict=False)
    ]


@pytest.mark.parametrize("renderer_name", sorted(KEEPS_ALL_REASONING))
def test_the_next_prompt_continues_the_turn_that_the_model_wrote(
    renderer_name: str, tmp_path: Path
) -> None:
    sampler, recorder, model = run_agent(renderer_name, tmp_path, send_reasoning=True)

    # The prompt of the second call has the reasoning of the first call.
    assert "I should call add." in decode(sampler.calls[1].prompt.to_ints(), renderer_name)
    # In a tool round, the next prompt starts with the prompt and the sampled tokens.
    # After a new user message, Qwen3 and Qwen3.5 remove the earlier reasoning.
    assert continues(sampler, renderer_name) == [True, KEEPS_ALL_REASONING[renderer_name], True]

    # The records have the messages as the model got them.
    records = load_records(recorder.path)
    assert [m.get("reasoning_content") for m in records[1]["messages"]] == [
        None, None, "I should call add.", None,
    ]  # fmt: skip
    assert isinstance(model._client, ReasoningClient)
    assert isinstance(model._client.wrapped, RecordingClient)
    assert isinstance(model._async_client, AsyncReasoningClient)
    assert model._async_client.memory is model._client.memory
    assert len(model._client.memory) == 4

    # Training keeps the reasoning in the history and makes the prompts of inference.
    (conversation,) = build_conversations(recorder.path)
    turns = [m for m in conversation.messages if m["role"] == "assistant"]
    assert [bool(m.get(REASONING_SENT_KEY)) for m in turns] == [True, True, True, False]
    checked = conversation_to_checked_examples(
        conversation.messages,
        conversation.tools,
        make_renderer(renderer_name),
        base_model=BASE_MODELS[renderer_name],
    )
    assert [example.exact for example in checked] == [True, True, True, True]
    for example, call, text in zip(checked, sampler.calls, SCRIPTS[renderer_name], strict=True):
        assert example.model_input.to_ints() == call.prompt.to_ints() + encode(text, renderer_name)

    plan = train(
        [conversation],
        TrainConfig(
            base_model=BASE_MODELS[renderer_name],
            renderer=make_renderer(renderer_name),
            max_train_tokens=100_000,
        ),
        service_client=FakeServiceClient(),
    ).plan
    assert (plan.num_exact_examples, plan.num_prompt_mismatches) == (4, 0)


@pytest.mark.parametrize("renderer_name", sorted(KEEPS_ALL_REASONING))
def test_the_default_sends_no_reasoning(renderer_name: str, tmp_path: Path) -> None:
    sampler, recorder, model = run_agent(renderer_name, tmp_path)
    assert isinstance(model._client, RecordingClient)
    for call in sampler.calls[1:]:
        assert "I should call add." not in decode(call.prompt.to_ints(), renderer_name)
    assert continues(sampler, renderer_name) == [False, False, False]
    assert all("reasoning_content" not in m for m in load_records(recorder.path)[-1]["messages"])
    (conversation,) = build_conversations(recorder.path)
    assert not any(m.get(REASONING_SENT_KEY) for m in conversation.messages)


def test_a_renderer_without_reasoning_has_nothing_to_send(tmp_path: Path) -> None:
    sampler, _, model = run_agent("qwen3_5_disable_thinking", tmp_path, send_reasoning=True)
    assert len(model._client.memory) == 0
    plain, _, _ = run_agent("qwen3_5_disable_thinking", tmp_path / "plain")
    assert [c.prompt.to_ints() for c in sampler.calls] == [c.prompt.to_ints() for c in plain.calls]


def test_the_sync_client_and_the_async_client_have_one_memory(tmp_path: Path) -> None:
    sampler = FakeSamplingClient(SCRIPTS["qwen3_8"], renderer="qwen3_8")
    model = create_tinker_model(
        BASE_MODELS["qwen3_8"], sampling_client=sampler, send_reasoning=True
    )
    agent = ChatAgent(system_message=SYSTEM_PROMPT, model=model, tools=[FunctionTool(add)])
    assert asyncio.run(agent.astep(QUESTION)).msgs[0].content == "The answer is 5."
    assert agent.step("Now add 10 to that.").msgs[0].content == "Now it is 15."
    # The sync request has the reasoning of the two turns that the async client made.
    assert continues(sampler, "qwen3_8") == [True, True, True]


# One step with two tool rounds, then a second step. camel-ai 0.2.90 changes the
# sequence of the history in the second step (camel-ai/camel#4340).
TWO_ROUNDS = {
    "qwen3": [
        f"<think>\nFirst add.\n</think>\n\n{CALL}",
        f"<think>\nThen add ten.\n</think>\n\n{CALL_2}",
        "<think>\nThe result is 15.\n</think>\n\nIt is 15.<|im_end|>",
        "<think>\nSay it again.\n</think>\n\nIt is still 15.<|im_end|>",
    ],
    "qwen3_8": [
        f"First add.\n</think>\n\n{XML_CALL}",
        f"Then add ten.\n</think>\n\n{XML_CALL_2}",
        "The result is 15.\n</think>\n\nIt is 15.<|im_end|>",
        "Say it again.\n</think>\n\nIt is still 15.<|im_end|>",
    ],
}


@pytest.mark.parametrize("renderer_name", sorted(TWO_ROUNDS))
def test_training_stays_exact_when_camel_changes_the_sequence_of_the_history(
    renderer_name: str, tmp_path: Path
) -> None:
    script = TWO_ROUNDS[renderer_name]
    sampler = FakeSamplingClient(script, renderer=renderer_name)
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run")
    model = create_tinker_model(
        BASE_MODELS[renderer_name],
        sampling_client=sampler,
        recorder=recorder,
        agent_id="calculator",
        send_reasoning=True,
    )
    agent = ChatAgent(system_message=SYSTEM_PROMPT, model=model, tools=[FunctionTool(add)])
    assert agent.step("Add 2 and 3, then add 10.").msgs[0].content == "It is 15."
    assert agent.step("Say it again.").msgs[0].content == "It is still 15."

    renderer = make_renderer(renderer_name)
    checked = [
        example
        for conversation in build_conversations(recorder.path)
        for example in conversation_to_checked_examples(
            conversation.messages,
            conversation.tools,
            renderer,
            base_model=BASE_MODELS[renderer_name],
        )
    ]
    seen = [
        call.prompt.to_ints() + encode(text, renderer_name)
        for call, text in zip(sampler.calls, script, strict=True)
    ]
    assert sorted(example.model_input.to_ints() for example in checked) == sorted(seen)
    assert all(example.exact for example in checked)


def test_send_reasoning_is_for_the_native_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "k")
    with pytest.raises(ValueError, match="send_reasoning applies to the 'native' transport"):
        create_tinker_model(
            "tinker://run/sampler_weights/final", transport="openai", send_reasoning=True
        )


def test_the_token_counter_counts_the_reasoning_that_the_backend_adds() -> None:
    tokenizer = make_renderer().tokenizer
    plain = TokenizerTokenCounter(tokenizer)
    reasoning = "I should call add, because the question is a sum."
    request = [SYSTEM, USER, call_message(), tool_message()]
    with_reasoning = [SYSTEM, USER, call_message(reasoning_content=reasoning), tool_message()]
    # A message that has reasoning counts with its reasoning.
    added = len(plain.encode(reasoning))
    assert plain.count_tokens_from_messages(with_reasoning) == (
        plain.count_tokens_from_messages(request) + added
    )

    # The counter of a backend with send_reasoning counts the request as the model gets it.
    sampler = FakeSamplingClient([], renderer="qwen3")
    model: Any = create_tinker_model(
        BASE_MODELS["qwen3"], sampling_client=sampler, send_reasoning=True
    )
    before = model.token_counter.count_tokens_from_messages(request)
    assert before == plain.count_tokens_from_messages(request)
    model._client.memory.remember([SYSTEM, USER], call_message(reasoning_content=reasoning))
    assert model.token_counter.count_tokens_from_messages(request) == before + added
    # A backend without send_reasoning has the plain counter.
    default: Any = create_tinker_model(BASE_MODELS["qwen3"], sampling_client=sampler)
    assert default.token_counter.count_tokens_from_messages(request) == before


# The client ------------------------------------------------------------------


class EchoCompletions:
    """Gives one choice with reasoning for each request, and keeps the requests."""

    def __init__(self, choices: int = 1) -> None:
        self.requests: list[dict[str, Any]] = []
        self._choices = choices

    def create(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        number = len(self.requests)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"Answer {number}.{index}",
                        "reasoning_content": f"Reasoning {number}.{index}",
                    }
                }
                for index in range(self._choices)
            ]
        }

    def with_raw_response(self) -> str:
        return "raw"


class EchoClient:
    def __init__(self, choices: int = 1) -> None:
        self.completions = EchoCompletions(choices)
        self.chat = self
        self.api_key = "k"


def test_the_client_remembers_each_choice_and_passes_other_attributes() -> None:
    inner = EchoClient(choices=2)
    client = ReasoningClient(inner)
    assert client.wrapped is inner and client.api_key == "k"
    assert client.chat.completions.with_raw_response() == "raw"

    client.chat.completions.create(model="m", messages=[USER], n=2)
    assert inner.completions.requests[0] == {"model": "m", "messages": [USER], "n": 2}
    assert len(client.memory) == 2
    # The caller continues with the second choice.
    client.chat.completions.create(
        model="m", messages=[USER, {"role": "assistant", "content": "Answer 1.1"}, USER]
    )
    sent = inner.completions.requests[1]["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": "Answer 1.1",
        "reasoning_content": "Reasoning 1.1",
    }

    # A request without a list of messages goes to the wrapped client as it is.
    client.chat.completions.create(model="m")
    assert inner.completions.requests[2] == {"model": "m"}
