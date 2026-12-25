import json
from typing import Any

import pytest
from tinker_cookbook.messages import ToolCall, UnparsedToolCall
from tml_renderers import renderers as presets

from camel_tinker.rendering import (
    MALFORMED,
    SAMPLED_KEY,
    STOP_SEQUENCE,
    ConversionError,
    assistant_signature,
    conversation_to_examples,
    describe_renderer,
    load_renderer,
    parse_completion,
    render_prompt,
    renderer_config,
    renderer_message_to_openai,
    split_reasoning,
    stop_sequences,
    strip_reasoning,
    to_renderer_messages,
    tool_specs_from_openai,
)

from .fakes import BASE_MODELS, RENDERERS, decode, encode, make_renderer

QWEN3 = BASE_MODELS["qwen3"]

ADD_TOOL: dict[str, Any] = {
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


def test_tools_are_declared_before_the_system_prompt() -> None:
    converted = to_renderer_messages(tool_conversation()[:2], [ADD_TOOL])
    assert [message["role"] for message in converted] == ["tool_declare", "system", "user"]
    assert isinstance(converted[0]["content"], str)
    # The declaration has the name, the description and the parameters. It does not
    # have fields that the renderers do not write, for example ``strict``.
    function = {key: ADD_TOOL["function"][key] for key in ("name", "description", "parameters")}
    assert json.loads(converted[0]["content"]) == [{"type": "function", "function": function}]
    assert converted[1] == {"role": "system", "content": "You are a calculator."}
    assert converted[2] == {"role": "user", "content": "What is 2+3?"}


def test_without_tools_the_system_prompt_stays_as_it_is() -> None:
    converted = to_renderer_messages(tool_conversation()[:2], None)
    assert converted == [
        {"role": "system", "content": "You are a calculator."},
        {"role": "user", "content": "What is 2+3?"},
    ]


def test_assistant_reasoning_and_tool_calls_are_converted() -> None:
    converted = to_renderer_messages(tool_conversation(), [ADD_TOOL])[1:]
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
        to_renderer_messages([message], None)
    with pytest.raises(ConversionError):
        render_prompt(make_renderer(), [message], None)


def test_tools_with_a_renderer_without_tool_format_raise() -> None:
    renderer = make_renderer("role_colon")
    with pytest.raises(ConversionError, match=r"Inkling2RoleColon\(\) cannot render"):
        render_prompt(renderer, [{"role": "user", "content": "hi"}], [ADD_TOOL])


def test_load_renderer_gives_the_default_of_the_model() -> None:
    assert renderer_config(load_renderer("Qwen/Qwen3.5-4B")) == {
        "renderer": "Qwen35",
        "strip_thinking_from_history": True,
        "enable_thinking": True,
        "config_version": 1,
    }


def test_load_renderer_accepts_a_renderer_or_its_config() -> None:
    renderer = presets.Qwen35.disable_thinking()
    assert load_renderer("Qwen/Qwen3.5-4B", renderer) is renderer
    config = renderer_config(renderer)
    assert config["enable_thinking"] is False
    # The config goes through JSON in the records, and gives the same renderer again.
    rebuilt = load_renderer("Qwen/Qwen3.5-4B", json.loads(json.dumps(config)))
    assert renderer_config(rebuilt) == config


def test_load_renderer_refuses_what_it_cannot_use() -> None:
    with pytest.raises(ValueError, match="has no default renderer"):
        load_renderer("meta-llama/Llama-3.1-8B")
    with pytest.raises(TypeError, match="renderer names such as 'qwen3_5' are not supported"):
        load_renderer("Qwen/Qwen3.5-4B", "qwen3_5")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"invalid \w+ config"):
        load_renderer("Qwen/Qwen3.5-4B", {"renderer": "Qwen35"})


def test_describe_renderer() -> None:
    config = renderer_config(presets.Qwen35())
    assert describe_renderer(config) == (
        "Qwen35(strip_thinking_from_history=True, enable_thinking=True)"
    )
    assert describe_renderer("qwen3_5") == "'qwen3_5'"  # a record of camel-tinker 0.2


@pytest.mark.parametrize("name", sorted(RENDERERS))
def test_stop_sequences_are_a_list(name: str) -> None:
    stops = stop_sequences(make_renderer(name))
    assert stops
    assert all(isinstance(stop, int) for stop in stops) or all(
        isinstance(stop, str) for stop in stops
    )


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


def test_a_tool_call_id_occurs_one_time_in_a_conversation() -> None:
    def call(call_id: str) -> ToolCall:
        return ToolCall(function=ToolCall.FunctionBody(name="add", arguments="{}"), id=call_id)

    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [call("functions.add:0"), call("functions.add:1"), call("functions.add:1")],
    }
    result = renderer_message_to_openai(message, used_call_ids=["functions.add:0"])  # type: ignore[arg-type]
    first, second, third = (item["id"] for item in result["tool_calls"])
    # The conversation has the first ID already, and the third repeats the second.
    assert first.startswith("call_")
    assert second == "functions.add:1"
    assert third.startswith("call_")
    assert len({first, second, third}) == 3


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
    renderer = make_renderer("qwen3_instruct")  # no thinking: one consistent format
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


def test_qwen3_rerender_matches_hf_template_for_thinking_then_tool_call() -> None:
    # The Qwen3 renderer of tinker-cookbook 0.8 wrote one newline more than the
    # Hugging Face template here ('</think>\n\n\n<tool_call>'). The renderer of
    # tml-renderers writes the template text.
    examples = conversation_to_examples(tool_conversation(), [ADD_TOOL], make_renderer("qwen3"))
    tokens, first = _check_mask(*examples[0])
    assert decode(tokens[first:]) == (
        '<think>\nI should call add.\n</think>\n\n<tool_call>\n{"name": "add", '
        '"arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
    )


NO_THINKING = {"qwen3_disable_thinking", "qwen3_instruct", "qwen3_5_disable_thinking"}


@pytest.mark.parametrize("name", ["qwen3_disable_thinking", "qwen3_5_disable_thinking"])
def test_a_turn_with_reasoning_does_not_render_if_thinking_is_off(name: str) -> None:
    # The trainer does not use such a conversation, and it logs a warning.
    with pytest.raises(ConversionError, match="thinking is disabled"):
        conversation_to_examples(tool_conversation(), [ADD_TOOL], make_renderer(name))


@pytest.mark.parametrize("name", sorted(set(RENDERERS) - {"role_colon"}))
def test_a_rerendered_example_starts_with_the_inference_prompt(name: str) -> None:
    # The two paths of the trainer must agree: a turn that is rendered again from
    # text gets the prompt that the native transport makes for that turn.
    renderer = make_renderer(name)
    conversation = tool_conversation()
    if name in NO_THINKING:
        del conversation[2]["reasoning_content"]
    examples = conversation_to_examples(conversation, [ADD_TOOL], renderer)
    assert len(examples) == 2
    for (model_input, weights), end in zip(examples, (2, 4), strict=True):
        tokens, first = _check_mask(model_input, weights)
        history = [strip_reasoning(m) for m in conversation[:end]]
        prompt, _ = render_prompt(renderer, history, [ADD_TOOL])
        assert tokens[:first] == prompt.to_ints()


def _with_sampled_tokens(message: dict, tokens: list[int], **overrides: str) -> dict:
    sampled = {
        "token_ids": tokens,
        "base_model": QWEN3,
        "renderer": renderer_config(make_renderer("qwen3")),
        "signature": assistant_signature(message, include_reasoning=True),
    }
    sampled.update(overrides)
    return {**message, SAMPLED_KEY: sampled}


def test_sampled_tokens_are_used_verbatim_after_the_generation_prompt() -> None:
    renderer = make_renderer("qwen3")
    conversation = tool_conversation()
    # Not the text that the renderer writes for this turn: the tokens stay as sampled.
    sampled_text = (
        '<think>\nI should call add.\n</think>\n\n\n<tool_call>\n{"name":"add",'
        '"arguments":{"a":2,"b":3}}\n</tool_call><|im_end|>'
    )
    conversation[2] = _with_sampled_tokens(conversation[2], encode(sampled_text))
    examples = conversation_to_examples(conversation, [ADD_TOOL], renderer, base_model=QWEN3)
    tokens, first = _check_mask(*examples[0])
    prompt, _ = render_prompt(renderer, conversation[:2], [ADD_TOOL])
    assert tokens[:first] == prompt.to_ints()
    assert decode(tokens[first:]) == sampled_text


@pytest.mark.parametrize(
    "overrides",
    [
        {"base_model": "other/model"},
        {"renderer": renderer_config(presets.Qwen3.instruct())},
        {"renderer": "qwen3"},  # a record of camel-tinker 0.2 names the old renderer
        {"signature": "stale"},
    ],
)
def test_sampled_tokens_are_ignored_when_they_no_longer_apply(overrides: dict) -> None:
    renderer = make_renderer("qwen3")
    conversation = tool_conversation()
    bogus = encode("not what the renderer would write<|im_end|>")
    conversation[2] = _with_sampled_tokens(conversation[2], bogus, **overrides)
    examples = conversation_to_examples(conversation, [ADD_TOOL], renderer, base_model=QWEN3)
    tokens, first = _check_mask(*examples[0])
    assert "not what the renderer" not in decode(tokens[first:])


def test_sampled_tokens_need_the_base_model() -> None:
    conversation = tool_conversation()
    bogus = encode("bogus<|im_end|>")
    conversation[2] = _with_sampled_tokens(conversation[2], bogus)
    examples = conversation_to_examples(conversation, [ADD_TOOL], make_renderer("qwen3"))
    tokens, first = _check_mask(*examples[0])
    assert "bogus" not in decode(tokens[first:])


def test_history_reasoning_is_not_rendered() -> None:
    renderer = make_renderer("qwen3_5_preserve_thinking")
    examples = conversation_to_examples(tool_conversation(), [ADD_TOOL], renderer)
    second_tokens = examples[1][0].to_ints()
    assert "I should call add." not in decode(second_tokens, "qwen3_5")


def test_history_reasoning_is_rendered_if_the_caller_sent_it_back() -> None:
    renderer = make_renderer("qwen3_5_preserve_thinking")
    conversation = tool_conversation()
    conversation[2]["reasoning_sent"] = True
    examples = conversation_to_examples(conversation, [ADD_TOOL], renderer)
    second_tokens = examples[1][0].to_ints()
    assert "I should call add." in decode(second_tokens, "qwen3_5")


def test_untrainable_turns_are_skipped() -> None:
    conversation = tool_conversation()
    conversation[2]["trainable"] = False
    examples = conversation_to_examples(conversation, [ADD_TOOL], make_renderer())
    assert len(examples) == 1


def _parse(text: str, name: str = "qwen3", **kwargs):
    renderer = make_renderer(name)
    _, parser = render_prompt(renderer, tool_conversation()[:2], [ADD_TOOL])
    return parse_completion(renderer, parser, encode(text, name), **kwargs)


def test_parse_completion_reads_reasoning_text_and_tool_calls() -> None:
    message, termination, unparsed = _parse(
        '<think>\nI should call add.\n</think>\n\n<tool_call>\n{"name": "add", '
        '"arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
    )
    assert (termination, unparsed) == (STOP_SEQUENCE, 0)
    assert message["reasoning_content"] == "I should call add."
    assert message["content"] == ""
    (call,) = message["tool_calls"]
    assert call["function"]["name"] == "add"
    assert json.loads(call["function"]["arguments"]) == {"a": 2, "b": 3}


def test_parse_completion_keeps_the_text_of_a_response_without_end_token() -> None:
    message, termination, unparsed = _parse("<think>\nI should call add and then")
    assert (termination, unparsed) == (MALFORMED, 0)
    assert message == {"role": "assistant", "content": "<think>\nI should call add and then"}


def test_parse_completion_keeps_a_tool_call_that_does_not_parse_as_text() -> None:
    broken = '<tool_call>\n{"name": "add", "arguments": {"a": 2, \n</tool_call>'
    message, termination, unparsed = _parse(f"<think>\nx\n</think>\n\n{broken}<|im_end|>")
    assert (termination, unparsed) == (MALFORMED, 1)
    assert "tool_calls" not in message
    assert message["content"] == broken
    assert message["reasoning_content"] == "x"


XML_CALL = (
    "<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n"
    "<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>"
)
JSON_CALL = '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call>'


@pytest.mark.parametrize(
    ("name", "text", "reasoning"),
    [
        ("qwen3", f"{JSON_CALL}\n\nafter the call<|im_end|>", None),
        ("qwen3_5", f"plan\n</think>\n\n{XML_CALL}\n\nafter the call<|im_end|>", "plan"),
        ("qwen4", f"plan</think>{XML_CALL}after the call<|im_end|>", "plan"),
    ],
)
def test_parse_completion_keeps_text_that_follows_a_tool_call(
    name: str, text: str, reasoning: str | None
) -> None:
    # The parser reads the call and stops at the text, which is not in the sequence
    # of the format. The call must stay a tool call, and no text must be lost.
    message, termination, unparsed = _parse(text, name)
    assert (termination, unparsed) == (MALFORMED, 0)
    assert [call["function"]["name"] for call in message["tool_calls"]] == ["add"]
    assert message["content"] == "after the call"
    assert message.get("reasoning_content") == reasoning


def test_parse_completion_keeps_a_second_think_block_as_text() -> None:
    message, termination, _ = _parse(
        "plan\n</think>\n\nanswer<think>more</think>\n\nend<|im_end|>", "qwen3_5"
    )
    assert termination == MALFORMED
    assert message["reasoning_content"] == "plan"
    assert message["content"] == "answer\n<think>more</think>\n\nend"


def test_parse_completion_with_an_added_end_token_is_not_a_complete_response() -> None:
    # A stop sequence of the caller ended this response: the model did not write the
    # end token. The response parses, but its sampled tokens are not a complete turn.
    message, termination, unparsed = _parse(
        "The answer is 5.", "qwen3_instruct", add_end_token=True
    )
    assert message == {"role": "assistant", "content": "The answer is 5."}
    assert (termination, unparsed) == (MALFORMED, 0)
    complete = _parse("The answer is 5.<|im_end|>", "qwen3_instruct", add_end_token=True)
    assert complete.termination == STOP_SEQUENCE


@pytest.mark.parametrize("name", ["qwen3_5", "qwen3_8"])
def test_these_renderers_accept_only_one_system_message_at_the_start(name: str) -> None:
    # The chat template of these models has the same rule.
    system, user = tool_conversation()[:2]
    for messages in ([system, system, user], [system, user, system, user]):
        with pytest.raises(ConversionError, match="system message"):
            render_prompt(make_renderer(name), messages, None)
        render_prompt(make_renderer("qwen4"), messages, None)  # no error


def test_parse_completion_accepts_a_response_that_is_only_the_end_token() -> None:
    message, termination, unparsed = _parse("<|im_end|>", "qwen3_instruct")
    assert (termination, unparsed) == (STOP_SEQUENCE, 0)
    assert message == {"role": "assistant", "content": ""}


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
