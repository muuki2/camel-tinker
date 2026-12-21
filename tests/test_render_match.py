"""Training must show the model exactly what it saw at inference.

A real CAMEL ChatAgent with a tool runs on the native transport. The fake sampler
keeps every prompt it receives and answers with scripted tokens. The recorded run
is turned into training examples, and each example must be token-for-token the
prompt the model saw followed by the tokens it sampled, with loss on the sampled
tokens only.
"""

from pathlib import Path

import pytest
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool

from camel_tinker import (
    TrainConfig,
    TrajectoryRecorder,
    build_conversations,
    create_tinker_model,
    train,
)
from camel_tinker.native import TinkerChatClient
from camel_tinker.rendering import (
    REASONING_SENT_KEY,
    SAMPLED_KEY,
    conversation_to_checked_examples,
    conversation_to_examples,
)

from .agent_helpers import QUESTION, SYSTEM_PROMPT, add
from .fakes import FakeSamplingClient, decode, encode, fake_renderer

CALL = '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
CALL_2 = '<tool_call>\n{"name": "add", "arguments": {"a": 5, "b": 10}}\n</tool_call><|im_end|>'

# Qwen3.5 writes tool calls as XML, and its generation prompt already opens the think block.
XML_CALL = (
    "<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n"
    "<parameter=b>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>"
)
XML_CALL_2 = (
    "<tool_call>\n<function=add>\n<parameter=a>\n5\n</parameter>\n"
    "<parameter=b>\n10\n</parameter>\n</function>\n</tool_call><|im_end|>"
)

# What each renderer's model generates after its generation prompt, per turn.
SCRIPTS = {
    "qwen3": [
        f"<think>\nI should call add.\n</think>\n\n{CALL}",
        "<think>\nThe tool returned 5.\n</think>\n\nThe answer is 5.<|im_end|>",
        f"<think>\nAdd 10 to 5.\n</think>\n\n{CALL_2}",
        "<think>\nThe tool returned 15.\n</think>\n\nNow it is 15.<|im_end|>",
    ],
    "qwen3_disable_thinking": [
        CALL,
        "The answer is 5.<|im_end|>",
        CALL_2,
        "Now it is 15.<|im_end|>",
    ],
    "qwen3_instruct": [
        CALL,
        "The answer is 5.<|im_end|>",
        CALL_2,
        "Now it is 15.<|im_end|>",
    ],
    # The renderer that tinker-cookbook recommends for Qwen/Qwen3.5-4B.
    "qwen3_5": [
        f"I should call add.\n</think>\n\n{XML_CALL}",
        "The tool returned 5.\n</think>\n\nThe answer is 5.<|im_end|>",
        f"Add 10 to 5.\n</think>\n\n{XML_CALL_2}",
        "The tool returned 15.\n</think>\n\nNow it is 15.<|im_end|>",
    ],
    "qwen3_5_disable_thinking": [
        XML_CALL,
        "The answer is 5.<|im_end|>",
        XML_CALL_2,
        "Now it is 15.<|im_end|>",
    ],
    # The renderer that tinker-cookbook recommends for Qwen/Qwen3.8-27B. The Qwen4
    # renderer is not here: it needs its own tokenizer, which is a download.
    "qwen3_8_xhigh_reasoning": [
        f"I should call add.\n</think>\n\n{XML_CALL}",
        "The tool returned 5.\n</think>\n\nThe answer is 5.<|im_end|>",
        f"Add 10 to 5.\n</think>\n\n{XML_CALL_2}",
        "The tool returned 15.\n</think>\n\nNow it is 15.<|im_end|>",
    ],
}


def run_agent(renderer_name: str, tmp_path: Path):
    """Two questions to one tool-using agent: four model calls, two of them tool calls."""
    sampler = FakeSamplingClient(SCRIPTS[renderer_name])
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run")
    model = create_tinker_model(
        "fake/qwen3",
        base_model="fake/qwen3",
        renderer_name=renderer_name,
        renderer=fake_renderer(renderer_name),
        sampling_client=sampler,
        recorder=recorder,
    )
    agent = ChatAgent(system_message=SYSTEM_PROMPT, model=model, tools=[FunctionTool(add)])
    with recorder.tag(agent_id="calculator"):
        assert agent.step(QUESTION).msgs[0].content == "The answer is 5."
        assert agent.step("Now add 10 to that.").msgs[0].content == "Now it is 15."
    (conversation,) = build_conversations(recorder.path)
    return sampler, conversation


@pytest.mark.parametrize("renderer_name", sorted(SCRIPTS))
def test_training_examples_equal_inference_prompts_plus_sampled_tokens(
    renderer_name: str, tmp_path: Path
) -> None:
    sampler, conversation = run_agent(renderer_name, tmp_path)
    roles = [m["role"] for m in conversation.messages]
    assert roles == [
        "system", "user", "assistant", "tool", "assistant",
        "user", "assistant", "tool", "assistant",
    ]  # fmt: skip

    examples = conversation_to_examples(
        conversation.messages,
        conversation.tools,
        fake_renderer(renderer_name),
        base_model="fake/qwen3",
        renderer_name=renderer_name,
    )
    assert len(examples) == len(sampler.calls) == 4

    for (model_input, weights), call, sampled_text in zip(
        examples, sampler.calls, SCRIPTS[renderer_name], strict=True
    ):
        prompt = call.prompt.to_ints()
        sampled = encode(sampled_text)
        assert model_input.to_ints() == prompt + sampled
        assert weights.tolist() == [0.0] * len(prompt) + [1.0] * len(sampled)


@pytest.mark.parametrize(
    "renderer_name",
    [
        "qwen3_disable_thinking",
        "qwen3_instruct",
        "qwen3_5",
        "qwen3_5_disable_thinking",
        "qwen3_8_xhigh_reasoning",
    ],
)
def test_rerendering_from_text_matches_too_for_renderers_without_known_drift(
    renderer_name: str, tmp_path: Path
) -> None:
    """Without sampled tokens (the openai transport), turns are re-rendered from text."""
    sampler, conversation = run_agent(renderer_name, tmp_path)
    for message in conversation.messages:
        message.pop(SAMPLED_KEY, None)

    examples = conversation_to_examples(
        conversation.messages, conversation.tools, fake_renderer(renderer_name)
    )
    for (model_input, weights), call, sampled_text in zip(
        examples, sampler.calls, SCRIPTS[renderer_name], strict=True
    ):
        prompt = call.prompt.to_ints()
        tokens = model_input.to_ints()
        assert tokens[: len(prompt)] == prompt
        assert decode(tokens[len(prompt) :]) == sampled_text
        assert weights.tolist() == [0.0] * len(prompt) + [1.0] * (len(tokens) - len(prompt))


# One step with two tool rounds, then a second step.
TWO_ROUNDS = [CALL, CALL_2, "It is 15.<|im_end|>", "It is still 15.<|im_end|>"]


def run_two_round_agent(tmp_path: Path):
    sampler = FakeSamplingClient(TWO_ROUNDS)
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl", run_id="run")
    model = create_tinker_model(
        "fake/qwen3",
        base_model="fake/qwen3",
        renderer_name="qwen3_instruct",
        renderer=fake_renderer("qwen3_instruct"),
        sampling_client=sampler,
        recorder=recorder,
    )
    agent = ChatAgent(system_message=SYSTEM_PROMPT, model=model, tools=[FunctionTool(add)])
    with recorder.tag(agent_id="calculator"):
        assert agent.step("Add 2 and 3, then add 10.").msgs[0].content == "It is 15."
        assert agent.step("Say it again.").msgs[0].content == "It is still 15."
    return sampler, build_conversations(recorder.path)


def test_training_stays_exact_when_camel_reorders_the_history(tmp_path: Path) -> None:
    """Whatever order CAMEL sends, each call is trained with the prompt the model saw."""
    sampler, conversations = run_two_round_agent(tmp_path)
    renderer = fake_renderer("qwen3_instruct")
    trained = [
        model_input.to_ints()
        for conversation in conversations
        for model_input, _ in conversation_to_examples(
            conversation.messages,
            conversation.tools,
            renderer,
            base_model="fake/qwen3",
            renderer_name="qwen3_instruct",
        )
    ]
    seen = [
        call.prompt.to_ints() + encode(text)
        for call, text in zip(sampler.calls, TWO_ROUNDS, strict=True)
    ]
    assert sorted(trained) == sorted(seen)


@pytest.mark.xfail(
    reason="camel-ai 0.2.90 BaseModelBackend.preprocess_messages puts the final answer of a "
    "step before the second tool round of that step when it sends the history in the next "
    "step. That request does not continue the previous request, so build_conversations "
    "starts a new conversation there. Upstream report: camel-ai/camel#4340.",
    strict=False,
)
def test_a_step_with_two_tool_rounds_stays_one_conversation(tmp_path: Path) -> None:
    _, conversations = run_two_round_agent(tmp_path)
    assert len(conversations) == 1


# --- The package checks the match itself, for each training run. ---


def plan_for(conversations: list, renderer_name: str):
    config = TrainConfig(
        base_model="fake/qwen3", renderer_name=renderer_name, max_train_tokens=1_000_000
    )
    return train(conversations, config, dry_run=True, renderer=fake_renderer(renderer_name)).plan


@pytest.mark.parametrize("renderer_name", sorted(SCRIPTS))
def test_the_training_plan_reports_that_every_example_is_exact(
    renderer_name: str, tmp_path: Path
) -> None:
    _, conversation = run_agent(renderer_name, tmp_path)
    plan = plan_for([conversation], renderer_name)
    assert (plan.num_train_examples, plan.num_exact_examples) == (4, 4)
    assert plan.num_prompt_mismatches == 0
    assert "4 of 4 examples are exact, 0 have a different prompt" in plan.summary()


def test_the_training_plan_reports_prompts_that_differ_from_inference(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _, conversation = run_agent("qwen3_instruct", tmp_path)
    # A transform that edits the system prompt changes every prompt, on purpose.
    conversation.messages[0]["content"] += " Be brief."
    with caplog.at_level("WARNING"):
        plan = plan_for([conversation], "qwen3_instruct")
    assert (plan.num_train_examples, plan.num_exact_examples) == (4, 0)
    assert plan.num_prompt_mismatches == 4
    assert "4 of 4 examples have a prompt that differs" in caplog.text


def test_the_reordered_history_of_camel_still_gives_exact_examples(tmp_path: Path) -> None:
    _, conversations = run_two_round_agent(tmp_path)
    plan = plan_for(conversations, "qwen3_instruct")
    assert (plan.num_train_examples, plan.num_exact_examples) == (4, 4)
    assert plan.num_prompt_mismatches == 0


def test_examples_without_a_recorded_prompt_are_not_counted_as_exact(tmp_path: Path) -> None:
    _, conversation = run_agent("qwen3_instruct", tmp_path)
    for message in conversation.messages:
        message.pop(SAMPLED_KEY, None)  # as the openai transport records it
    plan = plan_for([conversation], "qwen3_instruct")
    assert (plan.num_train_examples, plan.num_exact_examples) == (4, 0)
    assert plan.num_prompt_mismatches == 0


def test_reasoning_that_a_caller_sends_back_stays_in_the_training_prompt(tmp_path: Path) -> None:
    """CAMEL drops earlier reasoning. A caller that keeps it must be trained the same way."""
    renderer_name = "qwen3_5_preserve_thinking"
    script = ["Add them.\n</think>\n\nFive.<|im_end|>", "One more.\n</think>\n\nSix.<|im_end|>"]
    sampler = FakeSamplingClient(script)
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    client = recorder.wrap(
        TinkerChatClient(
            sampler,
            fake_renderer(renderer_name),
            model_name="fake/qwen3",
            base_model="fake/qwen3",
            renderer_name=renderer_name,
        ),
        transport="native",
    )
    messages: list = [{"role": "user", "content": "What is 2+3?"}]
    first = client.chat.completions.create(messages=messages).choices[0].message
    assert (first.content, first.reasoning_content) == ("Five.", "Add them.")
    messages += [
        {"role": "assistant", "content": first.content, "reasoning_content": "Add them."},
        {"role": "user", "content": "And plus 1?"},
    ]
    client.chat.completions.create(messages=messages)
    assert "Add them." in decode(sampler.calls[1].prompt.to_ints())  # the model saw it

    (conversation,) = build_conversations(recorder.path)
    assert conversation.messages[1][REASONING_SENT_KEY] is True
    examples = conversation_to_checked_examples(
        conversation.messages,
        conversation.tools,
        fake_renderer(renderer_name),
        base_model="fake/qwen3",
        renderer_name=renderer_name,
    )
    assert [e.exact for e in examples] == [True, True]
    for example, call, text in zip(examples, sampler.calls, script, strict=True):
        assert example.model_input.to_ints() == call.prompt.to_ints() + encode(text)
