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

from camel_tinker import TrajectoryRecorder, build_conversations, create_tinker_model
from camel_tinker.rendering import SAMPLED_KEY, conversation_to_examples

from .agent_helpers import QUESTION, SYSTEM_PROMPT, add
from .fakes import FakeSamplingClient, decode, encode, fake_renderer

CALL = '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
CALL_2 = '<tool_call>\n{"name": "add", "arguments": {"a": 5, "b": 10}}\n</tool_call><|im_end|>'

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


@pytest.mark.parametrize("renderer_name", ["qwen3_disable_thinking", "qwen3_instruct"])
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
