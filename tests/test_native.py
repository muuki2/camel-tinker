import asyncio
import json
import logging

import pytest

from camel_tinker.native import DEFAULT_MAX_TOKENS, AsyncTinkerChatClient, TinkerChatClient
from camel_tinker.rendering import (
    prompt_fingerprint,
    render_prompt,
    renderer_config,
    stop_sequences,
)

from .fakes import BASE_MODELS, FakeSamplingClient, decode, encode, make_renderer

ADD_TOOL = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}
MESSAGES = [
    {"role": "system", "content": "You are a calculator."},
    {"role": "user", "content": "What is 2+3?"},
]
TOOL_CALL_TEXT = (
    '<think>\nI should call add.\n</think>\n\n<tool_call>\n{"name": "add", '
    '"arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
)


def make_client(script, *, renderer="qwen3", cls=TinkerChatClient, **kwargs):
    sampler = FakeSamplingClient(script, renderer=renderer, **kwargs)
    client = cls(
        sampler,
        make_renderer(renderer),
        model_name="tinker://run/sampler_weights/x",
        base_model=BASE_MODELS[renderer],
    )
    return client, sampler


def test_tool_call_is_parsed_into_openai_tool_calls() -> None:
    client, _ = make_client([TOOL_CALL_TEXT])
    completion = client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])

    (choice,) = completion.choices
    assert choice.finish_reason == "tool_calls"
    message = choice.message
    assert message.content == ""
    assert getattr(message, "reasoning_content", None) == "I should call add."
    (call,) = message.tool_calls or []
    assert call.type == "function"
    assert call.id
    assert call.function.name == "add"
    assert json.loads(call.function.arguments) == {"a": 2, "b": 3}


def test_a_tool_call_gets_an_id_that_the_conversation_does_not_have() -> None:
    client, _ = make_client([TOOL_CALL_TEXT, TOOL_CALL_TEXT])
    first = client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])
    (first_call,) = first.choices[0].message.tool_calls or []
    history = [
        *MESSAGES,
        first.choices[0].message.model_dump(exclude_none=True),
        {"role": "tool", "content": "5", "tool_call_id": first_call.id},
    ]
    second = client.chat.completions.create(messages=history, tools=[ADD_TOOL])
    (second_call,) = second.choices[0].message.tool_calls or []
    # CAMEL connects each tool result to its call with the ID.
    assert second_call.id and second_call.id != first_call.id


def test_final_answer_and_usage() -> None:
    client, sampler = make_client(["<think>\n\n</think>\n\nThe answer is 5.<|im_end|>"])
    completion = client.chat.completions.create(messages=MESSAGES)
    (choice,) = completion.choices
    assert choice.finish_reason == "stop"
    assert choice.message.content == "The answer is 5."
    assert choice.message.tool_calls is None
    assert getattr(choice.message, "reasoning_content", None) is None

    prompt_tokens = sampler.calls[0].prompt.length
    completion_tokens = len(encode("<think>\n\n</think>\n\nThe answer is 5.<|im_end|>"))
    assert completion.usage is not None
    assert completion.usage.prompt_tokens == prompt_tokens
    assert completion.usage.completion_tokens == completion_tokens
    assert completion.usage.total_tokens == prompt_tokens + completion_tokens


def test_completion_records_sampled_tokens_and_renderer() -> None:
    client, sampler = make_client([TOOL_CALL_TEXT])
    completion = client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])
    extra = completion.model_dump()["tinker"]
    assert extra["base_model"] == BASE_MODELS["qwen3"]
    assert extra["renderer"] == renderer_config(make_renderer("qwen3"))
    assert extra["renderer"] == client.renderer_config
    assert extra["prompt_token_count"] == sampler.calls[0].prompt.length
    assert extra["prompt_sha256"] == prompt_fingerprint(sampler.calls[0].prompt)
    (sampled,) = extra["choices"]
    assert decode(sampled["token_ids"]) == TOOL_CALL_TEXT
    assert sampled["termination"] == "stop_sequence"


def test_prompt_is_rendered_with_tools_and_default_sampling_params() -> None:
    client, sampler = make_client(["ok<|im_end|>"])
    client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL], model="ignored")

    renderer = client.renderer
    expected, _ = render_prompt(renderer, MESSAGES, [ADD_TOOL])
    (call,) = sampler.calls
    assert call.prompt.to_ints() == expected.to_ints()
    assert call.num_samples == 1
    assert call.sampling_params.max_tokens == DEFAULT_MAX_TOKENS
    assert call.sampling_params.temperature == 1.0
    assert call.sampling_params.top_k == -1  # Tinker's value for "no top-k"
    assert call.sampling_params.stop == stop_sequences(renderer)


def test_sampling_params_are_forwarded() -> None:
    client, sampler = make_client(["a<|im_end|>", "b<|im_end|>"])
    completion = client.chat.completions.create(
        messages=MESSAGES, n=2, max_tokens=64, temperature=0.2, top_p=0.9, top_k=20, seed=7
    )
    params = sampler.calls[0].sampling_params
    assert (params.max_tokens, params.temperature, params.top_p, params.seed) == (64, 0.2, 0.9, 7)
    assert params.top_k == 20
    assert sampler.calls[0].num_samples == 2
    assert [c.message.content for c in completion.choices] == ["a", "b"]


def test_max_completion_tokens_takes_precedence() -> None:
    client, sampler = make_client(["a<|im_end|>"])
    client.chat.completions.create(messages=MESSAGES, max_tokens=10, max_completion_tokens=20)
    assert sampler.calls[0].sampling_params.max_tokens == 20


@pytest.mark.parametrize(
    "text",
    [
        # invalid JSON inside the block
        'Let me add.\n<tool_call>\n{"name": "add", "arguments": {a: 2}}\n</tool_call><|im_end|>',
        # arguments missing
        '<tool_call>\n{"name": "add"}\n</tool_call><|im_end|>',
        # arguments not an object
        '<tool_call>\n{"name": "add", "arguments": [2, 3]}\n</tool_call><|im_end|>',
        # block never closed
        '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}<|im_end|>',
    ],
)
def test_malformed_tool_calls_become_text_not_tool_calls(text: str) -> None:
    client, _ = make_client([text], renderer="qwen3_instruct")
    completion = client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])
    (choice,) = completion.choices
    assert choice.message.tool_calls is None
    assert choice.finish_reason == "stop"
    # Nothing the model wrote is lost: the raw call text stays in the content.
    assert '"name": "add"' in (choice.message.content or "")
    assert completion.model_dump()["tinker"]["choices"][0]["unparsed_tool_calls"] == 1


def test_two_tool_calls_in_one_response() -> None:
    text = (
        '<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
    )
    client, _ = make_client([text], renderer="qwen3_instruct")
    completion = client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])
    (choice,) = completion.choices
    calls = choice.message.tool_calls or []
    assert [json.loads(c.function.arguments) for c in calls] == [{"a": 1, "b": 1}, {"a": 2, "b": 3}]
    assert choice.finish_reason == "tool_calls"
    # CAMEL connects each tool result to its call with the ID.
    assert len({c.id for c in calls}) == 2


def test_valid_and_invalid_calls_in_one_response() -> None:
    text = (
        '<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 1}}\n</tool_call>\n'
        "<tool_call>\n{broken}\n</tool_call><|im_end|>"
    )
    client, _ = make_client([text], renderer="qwen3_instruct")
    completion = client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])
    message = completion.choices[0].message
    assert [c.function.name for c in message.tool_calls or []] == ["add"]
    assert "{broken}" in (message.content or "")


def test_truncated_response_reports_length() -> None:
    client, _ = make_client(["The answer is"], stop_reason="length")
    completion = client.chat.completions.create(messages=MESSAGES)
    (choice,) = completion.choices
    assert choice.finish_reason == "length"
    assert choice.message.content == "The answer is"
    assert completion.model_dump()["tinker"]["choices"][0]["termination"] == "malformed"


def test_unparseable_response_falls_back_to_raw_text(caplog: pytest.LogCaptureFixture) -> None:
    # Two stop tokens make the Qwen3 renderer raise; the client must not crash.
    client, _ = make_client(["a<|im_end|>b<|im_end|>"])
    with caplog.at_level(logging.WARNING):
        completion = client.chat.completions.create(messages=MESSAGES)
    assert completion.choices[0].message.content == "a<|im_end|>b<|im_end|>"
    assert "did not parse" in caplog.text
    assert completion.model_dump()["tinker"]["choices"][0]["termination"] == "malformed"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"stream": True}, "stream"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"tool_choice": "required"}, "tool_choice"),
        ({"stop": ["END"]}, "stop"),
    ],
)
def test_unsupported_options_raise(kwargs: dict, match: str) -> None:
    client, sampler = make_client([])
    with pytest.raises(NotImplementedError, match=match):
        client.chat.completions.create(messages=MESSAGES, **kwargs)
    assert sampler.calls == []


def test_a_stop_sequence_of_the_caller_ends_a_response(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Only a renderer that stops on strings accepts a stop sequence of the caller.
    client, sampler = make_client(["Hi there"], renderer="role_colon")
    with caplog.at_level(logging.WARNING):
        completion = client.chat.completions.create(messages=MESSAGES, stop=["END"])
    assert sampler.calls[0].sampling_params.stop == ["\n\nUser:", "END"]
    (choice,) = completion.choices
    assert (choice.message.content, choice.finish_reason) == ("Hi there", "stop")
    (sampled,) = completion.model_dump()["tinker"]["choices"]
    # The record has the tokens that the model sampled, without an added end token.
    assert sampled["token_ids"] == encode("Hi there", "role_colon")
    # The model did not write its end token. Thus, the turn is not a complete turn
    # for training, and the dataset builder does not train it by default.
    assert sampled["termination"] == "malformed"
    assert "did not parse" not in caplog.text


def test_beta_endpoints_are_not_supported() -> None:
    client, _ = make_client([])
    with pytest.raises(NotImplementedError, match="beta"):
        client.beta.chat  # noqa: B018


def test_unknown_fields_warn_once(caplog: pytest.LogCaptureFixture) -> None:
    client, _ = make_client(["a<|im_end|>", "b<|im_end|>"])
    with caplog.at_level(logging.WARNING):
        client.chat.completions.create(messages=MESSAGES, frequency_penalty=0.5)
        client.chat.completions.create(messages=MESSAGES, frequency_penalty=0.5)
    assert caplog.text.count("frequency_penalty") == 1


def test_empty_messages_are_rejected() -> None:
    client, _ = make_client([])
    with pytest.raises(ValueError, match="messages"):
        client.chat.completions.create(messages=[])


def test_async_client_parses_tool_calls() -> None:
    client, sampler = make_client([TOOL_CALL_TEXT], cls=AsyncTinkerChatClient)

    async def run():
        return await client.chat.completions.create(messages=MESSAGES, tools=[ADD_TOOL])

    completion = asyncio.run(run())
    (call,) = completion.choices[0].message.tool_calls or []
    assert call.function.name == "add"
    assert len(sampler.calls) == 1


def test_unparseable_truncated_response_reports_length() -> None:
    client, _ = make_client(["a<|im_end|>b<|im_end|>"], stop_reason="length")
    completion = client.chat.completions.create(messages=MESSAGES)
    assert completion.choices[0].finish_reason == "length"
    assert completion.model_dump()["tinker"]["choices"][0]["termination"] == "malformed"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_completion_tokens": 0, "max_tokens": 50}, "max_tokens"),
        ({"n": 0}, "n must be"),
        ({"n": -1}, "n must be"),
    ],
)
def test_values_that_cannot_be_sampled_are_refused(kwargs: dict, match: str) -> None:
    client, sampler = make_client([])
    with pytest.raises(ValueError, match=match):
        client.chat.completions.create(messages=MESSAGES, **kwargs)
    assert sampler.calls == []


def test_arguments_that_were_not_given_use_the_defaults() -> None:
    from openai import NOT_GIVEN

    client, sampler = make_client(["a<|im_end|>"])
    client.chat.completions.create(
        messages=MESSAGES, n=NOT_GIVEN, max_tokens=NOT_GIVEN, temperature=NOT_GIVEN, tools=NOT_GIVEN
    )
    (call,) = sampler.calls
    assert (call.num_samples, call.sampling_params.max_tokens) == (1, DEFAULT_MAX_TOKENS)
    assert call.sampling_params.temperature == 1.0


def test_extra_body_warns_one_time_because_it_changes_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _ = make_client(["a<|im_end|>", "b<|im_end|>"])
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    with caplog.at_level(logging.WARNING):
        client.chat.completions.create(messages=MESSAGES, extra_body=body)
        client.chat.completions.create(messages=MESSAGES, extra_body=body, extra_headers={"a": "b"})
    assert caplog.text.count("ignores extra_body (chat_template_kwargs)") == 1
    assert "pass another renderer" in caplog.text
    assert "extra_headers" not in caplog.text


class SlowFuture:
    """A sample that does not finish; it reports the timeout it was given."""

    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    def result(self, timeout: float | None = None):
        self.timeouts.append(timeout)
        raise TimeoutError

    def __await__(self):
        return asyncio.sleep(3600).__await__()


class SlowSamplingClient:
    def __init__(self) -> None:
        self.future = SlowFuture()

    def sample(self, prompt, num_samples, sampling_params):
        return self.future


def slow_client(cls, **kwargs):
    sampler = SlowSamplingClient()
    client = cls(
        sampler,
        make_renderer("qwen3"),
        model_name="m",
        base_model=BASE_MODELS["qwen3"],
        **kwargs,
    )
    return client, sampler


def test_a_timeout_limits_the_wait_for_a_sample() -> None:
    client, sampler = slow_client(TinkerChatClient, timeout=30)
    with pytest.raises(TimeoutError):
        client.chat.completions.create(messages=MESSAGES)
    with pytest.raises(TimeoutError):
        client.chat.completions.create(messages=MESSAGES, timeout=2.5)  # the request wins
    assert sampler.future.timeouts == [30.0, 2.5]


def test_a_timeout_limits_the_wait_for_a_sample_async() -> None:
    client, _ = slow_client(AsyncTinkerChatClient, timeout=0.01)
    with pytest.raises(TimeoutError):
        asyncio.run(client.chat.completions.create(messages=MESSAGES))


def test_a_timeout_and_a_default_length_must_be_positive() -> None:
    with pytest.raises(ValueError, match="timeout"):
        slow_client(TinkerChatClient, timeout=0)
    with pytest.raises(ValueError, match="default_max_tokens"):
        slow_client(TinkerChatClient, default_max_tokens=0)
