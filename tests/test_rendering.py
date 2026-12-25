import json

import pytest
from tinker_cookbook.renderers import ToolCall, UnparsedToolCall

from camel_tinker.rendering import (
    SAMPLED_KEY,
    ConversionError,
    assistant_signature,
    conversation_to_examples,
    renderer_message_to_openai,
    split_reasoning,
    strip_reasoning,
    to_renderer_messages,
    tool_specs_from_openai,
)

from .fakes import decode, encode, fake_renderer

ADD_TOOL = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}


def tool_conversation() -> list[dict]:
    return [
        {"role": "system", "content": "You are a calculator."},
        {"role": "user", "content": "What is 2+3?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should call add.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                }
            ],
        },
        {"role": "tool", "content": "5", "tool_call_id": "call_1"},
        {"role": "assistant", "content": "The answer is 5."},
    ]


def test_tool_specs_keep_name_description_parameters() -> None:
    (spec,) = tool_specs_from_openai([ADD_TOOL])
    assert spec["name"] == "add"
    assert spec["description"] == "Add two integers."
    assert spec["parameters"]["required"] == ["a", "b"]


def test_tool_specs_reject_non_function_tools() -> None:
    with pytest.raises(ConversionError):
        tool_specs_from_openai([{"type": "code_interpreter"}])


def test_system_prompt_is_merged_with_tools() -> None:
    renderer = fake_renderer()
    converted = to_renderer_messages(tool_conversation()[:2], [ADD_TOOL], renderer)
    assert converted[0]["role"] == "system"
    assert isinstance(converted[0]["content"], str)
    assert converted[0]["content"].startswith("You are a calculator.")
    assert '"name": "add"' in converted[0]["content"]
    assert converted[1] == {"role": "user", "content": "What is 2+3?"}


def test_assistant_reasoning_and_tool_calls_are_converted() -> None:
    converted = to_renderer_messages(tool_conversation(), [ADD_TOOL], fake_renderer())
    assistant = converted[2]
    assert assistant["content"][0] == {"type": "thinking", "thinking": "I should call add."}
    (call,) = assistant["tool_calls"]
    assert call.function.name == "add"
    assert json.loads(call.function.arguments) == {"a": 2, "b": 3}
    tool = converted[3]
    # CAMEL omits the function name on tool results; it is recovered from the call id.
    assert tool == {"role": "tool", "content": "5", "tool_call_id": "call_1", "name": "add"}


@pytest.mark.parametrize(
    "message",
    [
        {"role": "developer", "content": "x"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c", "function": {"name": "add", "arguments": "{not json"}}],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c", "function": {"name": "add", "arguments": "[1, 2]"}}],
        },
    ],
)
def test_unsupported_messages_raise(message: dict) -> None:
    with pytest.raises(ConversionError):
        to_renderer_messages([message], None, fake_renderer())


def test_tools_with_a_renderer_without_tool_format_raise() -> None:
    renderer = fake_renderer("role_colon")
    with pytest.raises(ConversionError, match="no tool-calling format"):
        to_renderer_messages([{"role": "user", "content": "hi"}], [ADD_TOOL], renderer)


def test_split_and_strip_reasoning() -> None:
    assert split_reasoning("<think>\nplan\n</think>\n\nanswer") == ("plan", "answer")
    assert split_reasoning("plain") == (None, "plain")
    stripped = strip_reasoning({"role": "assistant", "content": "x", "reasoning_content": "r"})
    assert stripped == {"role": "assistant", "content": "x"}


def test_renderer_message_to_openai_maps_thinking_and_tool_calls() -> None:
    message = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "add them"},
            {"type": "text", "text": "Calling add.\n"},
        ],
        "tool_calls": [
            ToolCall(function=ToolCall.FunctionBody(name="add", arguments='{"a": 1, "b": 2}'))
        ],
    }
    result = renderer_message_to_openai(message)  # type: ignore[arg-type]
    assert result["reasoning_content"] == "add them"
    assert result["content"] == "Calling add."
    (call,) = result["tool_calls"]
    assert call["id"].startswith("call_")
    assert call["function"] == {"name": "add", "arguments": '{"a": 1, "b": 2}'}


def test_renderer_message_to_openai_keeps_unparsed_tool_calls_as_text() -> None:
    raw = '<tool_call>{"name": "add", bad json}</tool_call>'
    message = {
        "role": "assistant",
        "content": "Let me add.",
        "unparsed_tool_calls": [UnparsedToolCall(raw_text=raw, error="Invalid JSON")],
    }
    result = renderer_message_to_openai(message)  # type: ignore[arg-type]
    assert "tool_calls" not in result
    assert result["content"] == f"Let me add.\n{raw}"


def _check_mask(model_input, weights) -> tuple[list[int], int]:
    """Assert weights are 0 then 1 (one trailing block) and return tokens and the split."""
    tokens = model_input.to_ints()
    mask = weights.tolist()
    assert len(mask) == len(tokens)
    first = mask.index(1.0)
    assert all(w == 0.0 for w in mask[:first])
    assert all(w == 1.0 for w in mask[first:])
    return tokens, first


def test_rerendered_examples_put_loss_on_assistant_tokens_only() -> None:
    renderer = fake_renderer("qwen3_instruct")  # no thinking: one consistent format
    conversation = tool_conversation()
    del conversation[2]["reasoning_content"]
    examples = conversation_to_examples(conversation, [ADD_TOOL], renderer)
    assert len(examples) == 2  # one per assistant turn

    expected_turns = [
        '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>',
        "The answer is 5.<|im_end|>",
    ]
    for (model_input, weights), expected in zip(examples, expected_turns, strict=True):
        tokens, first = _check_mask(model_input, weights)
        assert decode(tokens[first:]) == expected
        history = decode(tokens[:first])
        assert "What is 2+3?" in history
        assert history.endswith("<|im_start|>assistant\n")


@pytest.mark.xfail(
    reason="The tinker-cookbook Qwen3Renderer (seen in 0.8.2, 0.8.4, 0.8.5 and 0.9.0) writes "
    "'</think>\\n\\n\\n<tool_call>' "
    "where the Hugging Face Qwen3 template writes '</think>\\n\\n<tool_call>'. Re-rendered "
    "turns then differ from what the model generates; train on sampled tokens instead.",
    strict=False,
)
def test_qwen3_rerender_matches_hf_template_for_thinking_then_tool_call() -> None:
    examples = conversation_to_examples(tool_conversation(), [ADD_TOOL], fake_renderer("qwen3"))
    tokens, first = _check_mask(*examples[0])
    assert decode(tokens[first:]) == (
        '<think>\nI should call add.\n</think>\n\n<tool_call>\n{"name": "add", '
        '"arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
    )


def _with_sampled_tokens(message: dict, tokens: list[int], **overrides: str) -> dict:
    sampled = {
        "token_ids": tokens,
        "base_model": "fake/qwen3",
        "renderer": "qwen3",
        "signature": assistant_signature(message, include_reasoning=True),
    }
    sampled.update(overrides)
    return {**message, SAMPLED_KEY: sampled}


def test_sampled_tokens_are_used_verbatim_after_the_generation_prompt() -> None:
    renderer = fake_renderer("qwen3")
    conversation = tool_conversation()
    sampled_text = (
        '<think>\nI should call add.\n</think>\n\n<tool_call>\n{"name": "add", '
        '"arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
    )
    conversation[2] = _with_sampled_tokens(conversation[2], encode(sampled_text))
    examples = conversation_to_examples(
        conversation, [ADD_TOOL], renderer, base_model="fake/qwen3", renderer_name="qwen3"
    )
    tokens, first = _check_mask(*examples[0])
    prompt = renderer.build_generation_prompt(
        to_renderer_messages(conversation[:2], [ADD_TOOL], renderer)
    )
    assert tokens[:first] == prompt.to_ints()
    assert decode(tokens[first:]) == sampled_text


@pytest.mark.parametrize(
    "overrides",
    [{"base_model": "other/model"}, {"renderer": "qwen3_instruct"}, {"signature": "stale"}],
)
def test_sampled_tokens_are_ignored_when_they_no_longer_apply(overrides: dict) -> None:
    renderer = fake_renderer("qwen3")
    conversation = tool_conversation()
    bogus = encode("not what the renderer would write<|im_end|>")
    conversation[2] = _with_sampled_tokens(conversation[2], bogus, **overrides)
    examples = conversation_to_examples(
        conversation, [ADD_TOOL], renderer, base_model="fake/qwen3", renderer_name="qwen3"
    )
    tokens, first = _check_mask(*examples[0])
    assert "not what the renderer" not in decode(tokens[first:])


def test_sampled_tokens_need_model_and_renderer_names() -> None:
    conversation = tool_conversation()
    bogus = encode("bogus<|im_end|>")
    conversation[2] = _with_sampled_tokens(conversation[2], bogus)
    examples = conversation_to_examples(conversation, [ADD_TOOL], fake_renderer("qwen3"))
    tokens, first = _check_mask(*examples[0])
    assert "bogus" not in decode(tokens[first:])


def test_history_reasoning_is_not_rendered() -> None:
    renderer = fake_renderer("qwen3_5_preserve_thinking")
    examples = conversation_to_examples(tool_conversation(), [ADD_TOOL], renderer)
    second_tokens = examples[1][0].to_ints()
    assert "I should call add." not in decode(second_tokens)


def test_untrainable_turns_are_skipped() -> None:
    conversation = tool_conversation()
    conversation[2]["trainable"] = False
    examples = conversation_to_examples(conversation, [ADD_TOOL], fake_renderer())
    assert len(examples) == 1


def test_assistant_signature_ignores_formatting_but_not_content() -> None:
    a = {
        "role": "assistant",
        "content": "  Done. ",
        "tool_calls": [{"function": {"name": "f", "arguments": '{"x":1}'}}],
    }
    b = {
        "role": "assistant",
        "content": "Done.",
        "reasoning_content": "r",
        "tool_calls": [{"function": {"name": "f", "arguments": '{"x": 1}'}}],
    }
    assert assistant_signature(a) == assistant_signature(b)
    assert assistant_signature(a, include_reasoning=True) != assistant_signature(
        b, include_reasoning=True
    )
    assert assistant_signature(a) != assistant_signature({**a, "content": "Other."})
