"""Conversion between chat messages in the OpenAI format and the Tinker renderers.

CAMEL agents use the OpenAI chat format. A Tinker model gets tokens that a
renderer of the ``tml-renderers`` package makes. All code that changes one into
the other is in this module. Thus, the native transport (inference) and the
trainer render a conversation with the same code. If the two were different, the
trained model would be worse, and no error would tell you.

This module is also the only module of camel-tinker that imports the renderers
and the tinker-cookbook conversion. If these packages change, the changes are
necessary only here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import tinker
import torch
from tinker_cookbook import model_info
from tinker_cookbook.messages import (
    Message,
    TextPart,
    ThinkingPart,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
)
from tinker_cookbook.parsing import finished_parts, parse_reply, with_end_token
from tinker_cookbook.third_party.tml_renderers_compat import (
    conversation_prefix_with_tools,
    tinker_messages_to_message_list,
    tinker_messages_to_sft_message_list,
)
from tml_renderers import renderers as renderer_presets
from tml_renderers import tinker as tml_tinker
from tml_renderers.parse_errors import EmptyResponseError, ParseError
from tml_renderers.renderer import Parser, Renderer

__all__ = [
    "MALFORMED",
    "REASONING_SENT_KEY",
    "SAMPLED_KEY",
    "STOP_SEQUENCE",
    "TRAINABLE_KEY",
    "CheckedExample",
    "ConversionError",
    "OpenAIMessage",
    "OpenAITool",
    "ParsedCompletion",
    "Parser",
    "Renderer",
    "RendererConfig",
    "assistant_signature",
    "conversation_to_checked_examples",
    "conversation_to_examples",
    "describe_renderer",
    "load_renderer",
    "parse_completion",
    "prompt_fingerprint",
    "render_prompt",
    "renderer_config",
    "renderer_message_to_openai",
    "split_reasoning",
    "stop_sequences",
    "strip_reasoning",
    "to_renderer_messages",
    "tool_specs_from_openai",
]

OpenAIMessage = dict[str, Any]
"""A chat message in OpenAI Chat Completions format."""

OpenAITool = dict[str, Any]
"""A tool definition in OpenAI Chat Completions format (``{"type": "function", ...}``)."""

RendererConfig = dict[str, str | int | float | bool | None]
"""The settings of a renderer, as its ``to_config()`` method gives them.

The dict has the class name of the renderer, each argument of its constructor,
and a version number, for example ``{"renderer": "Qwen35", "enable_thinking":
True, "strip_thinking_from_history": True, "config_version": 1}``. JSON can
contain it. camel-tinker uses it as the identity of a renderer: the records
contain it, and :func:`load_renderer` makes the same renderer from it again."""

STOP_SEQUENCE = "stop_sequence"
"""The ``termination`` of a response that the model completed with its end token."""

MALFORMED = "malformed"
"""The ``termination`` of a response that has no end token or that does not parse."""

TRAINABLE_KEY = "trainable"
"""An optional boolean key on assistant messages. ``False`` removes the turn from the loss."""

SAMPLED_KEY = "tinker_sampled"
"""An optional key on assistant messages. It contains the token IDs that the model sampled.

Its value is a dict with ``token_ids``, ``base_model``, ``renderer`` (a
:data:`RendererConfig`), and ``signature`` (see :func:`assistant_signature`). If the record has
``prompt_sha256``, the dict has it also (see :func:`prompt_fingerprint`). The
dataset builder sets the key from the records of the native transport."""

REASONING_SENT_KEY = "reasoning_sent"
"""An optional boolean key on assistant messages.

``True`` tells that later requests sent the reasoning of the turn back to the
model. CAMEL does not send reasoning back. Thus, a turn without this key loses
its reasoning when it is in the history of a later turn. The dataset builder
sets the key for callers that send the reasoning back."""

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class ConversionError(ValueError):
    """The format of the renderer cannot contain a message or a tool."""


def renderer_config(renderer: Renderer) -> RendererConfig:
    """Return the settings of ``renderer`` as a dict that JSON can contain.

    Args:
        renderer: A renderer of the ``tml-renderers`` package.

    Returns:
        The class name, each constructor argument, and the version of the
        settings. :func:`load_renderer` makes the same renderer from the dict.
    """
    return dict(renderer.to_config())


def describe_renderer(config: object) -> str:
    """Return a short text for a renderer config, for logs and for the plan.

    Args:
        config: A :data:`RendererConfig`. A value of another type gives its ``repr``.
            Records of camel-tinker 0.2 contain a renderer name, which is a string.

    Returns:
        For example ``"Qwen35(strip_thinking_from_history=True, enable_thinking=True)"``.
    """
    if not isinstance(config, Mapping):
        return repr(config)
    arguments = ", ".join(
        f"{key}={value!r}"
        for key, value in config.items()
        if key not in ("renderer", "config_version")
    )
    return f"{config.get('renderer', 'renderer')}({arguments})"


def load_renderer(
    base_model: str, renderer: Renderer | Mapping[str, Any] | None = None
) -> Renderer:
    """Return the renderer to use for ``base_model``.

    A renderer contains its tokenizer. Thus, this function needs no download and
    no Tinker key.

    Args:
        base_model: A Tinker base model name, for example ``"Qwen/Qwen3.5-4B"``.
        renderer: One of these:

            * ``None``: the function returns the default renderer of the model.
            * A :data:`RendererConfig`, for example ``TrainResult.renderer_config``:
              the function makes the renderer that has these settings.
            * A renderer, for example
              ``tml_renderers.renderers.Qwen35.disable_thinking()``: the function
              returns it without a change.

    Returns:
        A renderer of the ``tml-renderers`` package.

    Raises:
        ValueError: If ``renderer`` is ``None`` and the model has no default
            renderer, or if the config is not a correct renderer config.
        TypeError: If ``renderer`` is a string. camel-tinker 0.2 used renderer
            names. The renderers of ``tml-renderers`` have no names.
    """
    if isinstance(renderer, str):
        raise TypeError(
            f"renderer names such as {renderer!r} are not supported; pass a renderer of "
            "tml_renderers.renderers, for example Qwen35.disable_thinking(), or a renderer config"
        )
    if renderer is None:
        try:
            return model_info.get_default_renderer(base_model)
        except ValueError as exc:
            raise ValueError(
                f"{base_model!r} has no default renderer in tml-renderers; "
                "pass a renderer of tml_renderers.renderers as renderer="
            ) from exc
    if isinstance(renderer, Mapping):
        return renderer_presets.from_config(renderer)
    return renderer


def stop_sequences(renderer: Renderer) -> list[int] | list[str]:
    """Return the stop sequences of ``renderer`` as a list.

    Returns:
        Token IDs or strings. Most renderers stop on the ID of their end token.
    """
    stop = renderer.stop()
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    if all(isinstance(item, str) for item in stop):
        return [str(item) for item in stop]
    return [int(item) for item in stop]


def tool_specs_from_openai(tools: Sequence[Mapping[str, Any]]) -> list[ToolSpec]:
    """Change OpenAI tool definitions into tinker-cookbook tool specifications.

    Args:
        tools: Tools in the OpenAI format, as CAMEL sends them.

    Returns:
        One :class:`~tinker_cookbook.messages.ToolSpec` for each tool.

    Raises:
        ConversionError: If a tool is not a function tool or has no name.
    """
    specs: list[ToolSpec] = []
    for tool in tools:
        if tool.get("type", "function") != "function":
            raise ConversionError(f"only function tools are supported, got {tool.get('type')!r}")
        function = tool.get("function")
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            raise ConversionError(f"tool has no function name: {tool!r}")
        parameters = function.get("parameters") or {"type": "object", "properties": {}}
        specs.append(
            ToolSpec(
                name=function["name"],
                description=str(function.get("description") or ""),
                parameters=dict(parameters),
            )
        )
    return specs


def prompt_fingerprint(prompt: tinker.ModelInput) -> str:
    """Return the SHA-256 of the token IDs of a prompt.

    The native transport records it for each call. Training compares it with the
    prompt that it makes again. The result shows if the model trains on the prompt
    that it saw at inference.

    Args:
        prompt: A model input that contains only text.

    Returns:
        A hex digest.
    """
    tokens = " ".join(str(int(token)) for token in prompt.to_ints())
    return hashlib.sha256(tokens.encode("ascii")).hexdigest()


def split_reasoning(content: str) -> tuple[str | None, str]:
    """Divide message content into the ``<think>...</think>`` blocks and the other text.

    Args:
        content: The message text. It can contain think blocks.

    Returns:
        ``(reasoning, text)``. ``reasoning`` is ``None`` if there is no think block.
    """
    blocks = _THINK_BLOCK.findall(content)
    if not blocks:
        return None, content
    reasoning = "\n".join(block.strip("\n") for block in blocks)
    return reasoning, _THINK_BLOCK.sub("", content).lstrip("\n")


def strip_reasoning(message: Mapping[str, Any]) -> OpenAIMessage:
    """Return a copy of ``message`` without reasoning.

    CAMEL does not send the earlier reasoning of an assistant back to the model.
    Thus, the result is the form that an assistant turn has in the history of later
    requests.
    """
    stripped = dict(message)
    stripped.pop("reasoning_content", None)
    stripped.pop("reasoning", None)
    content = stripped.get("content")
    if isinstance(content, str):
        stripped["content"] = split_reasoning(content)[1]
    return stripped


def _text_of(content: Any, *, role: str) -> str:
    """Change OpenAI message content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        texts: list[str] = []
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            else:
                kind = part.get("type") if isinstance(part, Mapping) else type(part).__name__
                raise ConversionError(
                    f"{role} message has a {kind!r} content part; only text is supported"
                )
        return "".join(texts)
    raise ConversionError(f"{role} message has unsupported content of type {type(content)}")


def _tool_calls_of(message: Mapping[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        function = raw.get("function") or {}
        name = function.get("name")
        arguments = function.get("arguments", "{}")
        if not isinstance(name, str) or not name:
            raise ConversionError(f"tool call has no function name: {raw!r}")
        if isinstance(arguments, Mapping):
            arguments = json.dumps(arguments)
        try:
            parsed = json.loads(arguments)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ConversionError(
                f"tool call {name!r} has arguments that are not valid JSON: {arguments!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ConversionError(f"tool call {name!r} arguments are not a JSON object")
        calls.append(
            ToolCall(
                function=ToolCall.FunctionBody(name=name, arguments=arguments),
                id=raw.get("id"),
            )
        )
    return calls


def to_renderer_messages(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[Message]:
    """Change a conversation in the OpenAI format into tinker-cookbook messages.

    These rules apply:

    * If there are tools, a ``tool_declare`` message is the start of the
      conversation. The text of the first system message follows it. The renderer
      writes the declaration in the format of its model. Inference and training use
      the same form.
    * If there are no tools, the first system message stays as it is.
    * The ``reasoning_content`` of an assistant message becomes a thinking part.
    * A tool result gets its function name from the tool call that has the same ID.
      Some renderers need the name, and CAMEL does not send it.

    Args:
        messages: Messages in the OpenAI format.
        tools: Tool definitions in the OpenAI format, or ``None``.

    Returns:
        Messages for :func:`render_prompt` and for the tinker-cookbook conversion.

    Raises:
        ConversionError: If a message has a part that camel-tinker does not
            support. Examples are images, unknown roles, and malformed tool calls.
    """
    remaining = list(messages)
    converted: list[Message] = []

    system_prompt: str | None = None
    if remaining and remaining[0].get("role") == "system":
        system_prompt = _text_of(remaining[0].get("content"), role="system")
        remaining = remaining[1:]

    if tools:
        converted.extend(
            conversation_prefix_with_tools(tool_specs_from_openai(tools), system_prompt or "")
        )
    elif system_prompt is not None:
        converted.append(Message(role="system", content=system_prompt))

    tool_names: dict[str, str] = {}
    for message in remaining:
        role = message.get("role")
        if role in ("system", "user"):
            converted.append(
                Message(role=role, content=_text_of(message.get("content"), role=role))
            )
        elif role == "assistant":
            converted.append(_assistant_to_renderer(message, tool_names))
        elif role == "tool":
            tool_message = Message(
                role="tool", content=_text_of(message.get("content"), role="tool")
            )
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str):
                tool_message["tool_call_id"] = call_id
            name = message.get("name") or (tool_names.get(call_id) if call_id else None)
            if isinstance(name, str):
                tool_message["name"] = name
            converted.append(tool_message)
        else:
            raise ConversionError(f"unsupported message role {role!r}")
    return converted


def _assistant_to_renderer(message: Mapping[str, Any], tool_names: dict[str, str]) -> Message:
    text = _text_of(message.get("content"), role="assistant")
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    inline_reasoning, text = split_reasoning(text)
    reasoning = reasoning or inline_reasoning

    result = Message(role="assistant", content=text)
    if reasoning:
        result["content"] = [
            ThinkingPart(type="thinking", thinking=str(reasoning)),
            TextPart(type="text", text=text),
        ]
    calls = _tool_calls_of(message)
    if calls:
        result["tool_calls"] = calls
        for call in calls:
            if call.id:
                tool_names[call.id] = call.function.name
    return result


def render_prompt(
    renderer: Renderer,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> tuple[tinker.ModelInput, Parser]:
    """Make the prompt for the next assistant turn of a conversation.

    The native transport calls this function for each request. The trainer calls
    it for each example that has sampled tokens. Thus, the two get the same prompt
    for the same conversation.

    Args:
        renderer: The renderer of the model.
        messages: The conversation in the OpenAI format.
        tools: Tool definitions in the OpenAI format, or ``None``.

    Returns:
        ``(prompt, parser)``. ``parser`` reads the response to this prompt (see
        :func:`parse_completion`).

    Raises:
        ConversionError: If the renderer cannot express a part of the
            conversation. Examples are images, unknown roles, malformed tool
            calls, and tools with a renderer that has no format for tool calls.
    """
    rendered = to_renderer_messages(messages, tools)
    try:
        spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(rendered))
        return tml_tinker.token_spans_to_tinker_model_input(spans), parser
    except (TypeError, ValueError) as exc:
        raise ConversionError(
            f"{describe_renderer(renderer.to_config())} cannot render the conversation: {exc}"
        ) from exc


class ParsedCompletion(NamedTuple):
    """One response of the model, parsed.

    Attributes:
        message: The assistant message in the OpenAI format.
        termination: :data:`STOP_SEQUENCE` if the sampled tokens end with the end
            token of the renderer and the response parsed. If not,
            :data:`MALFORMED`.
        unparsed_tool_calls: The number of tool calls that did not parse. Their
            text is in the content of ``message``.
    """

    message: OpenAIMessage
    termination: str
    unparsed_tool_calls: int


def parse_completion(
    renderer: Renderer,
    parser: Parser,
    tokens: Sequence[int],
    *,
    used_call_ids: Sequence[str] = (),
    add_end_token: bool = False,
) -> ParsedCompletion:
    """Parse the tokens that the model sampled into an assistant message.

    The function does not raise an error for a response that does not parse. All
    text that the model wrote stays in the message:

    * A response without the end token (for example, a response that stopped at
      ``max_tokens``) gives its decoded text as the content.
    * A tool call that does not parse stays as text in the content.
    * If the parser stops at a part that is not in the correct sequence (for
      example, text after a tool call), the parts before it stay as they are. The
      text of the other parts goes to the end of the content.

    Args:
        renderer: The renderer that made the prompt.
        parser: The parser that :func:`render_prompt` returned with the prompt.
        tokens: The sampled token IDs.
        used_call_ids: The tool call IDs that the conversation has already (see
            :func:`renderer_message_to_openai`).
        add_end_token: Put the end token of the renderer after ``tokens`` before
            the function parses them. Use it if a stop sequence of the caller
            completed the response. The parser reads only a response that has the
            end token. The termination of such a response is :data:`MALFORMED`,
            because the model did not write the end token.

    Returns:
        The message, with the data about how the response ended.
    """
    sampled = [int(token) for token in tokens]
    readable = with_end_token(renderer, sampled) if add_end_token else sampled
    # If the function added the end token, the model did not write it.
    termination = STOP_SEQUENCE if len(readable) == len(sampled) else MALFORMED
    unread = ""
    try:
        reply = parse_reply(parser, readable)
    except ValueError as exc:
        partial = finished_parts(renderer, readable, exc)
        if partial is None:
            logger.debug("a response did not parse (%s); its text stays as the content", exc)
            text = str(renderer.tokenizer.decode(sampled))
            return ParsedCompletion({"role": "assistant", "content": text}, MALFORMED, 0)
        reply = partial
        # A response that is only the end token is complete. In all other cases, the
        # parser did not read a part of the response.
        if not (isinstance(exc, ParseError) and isinstance(exc.kind, EmptyResponseError)):
            termination = MALFORMED
            if not partial.get("unparsed_tool_calls"):
                # tinker-cookbook gives the unread text only as an unparsed tool call.
                # For a part that is not in the correct sequence, it gives nothing.
                unread = _unread_text(renderer, readable, exc)
    unparsed = len(reply.get("unparsed_tool_calls", []))
    message = renderer_message_to_openai(reply, used_call_ids=used_call_ids)
    if unread:
        message["content"] = "\n".join(
            part for part in (message["content"].rstrip("\n"), unread) if part
        )
    return ParsedCompletion(message, termination, unparsed)


def _unread_text(renderer: Renderer, tokens: Sequence[int], error: ValueError) -> str:
    """Return the text of the tokens that the parser did not read, without the end token."""
    completed = getattr(error, "completed", None) or []
    rest = list(tokens[sum(count for _, count in completed) :])
    if rest and rest[-1] in stop_sequences(renderer):
        rest = rest[:-1]
    return str(renderer.tokenizer.decode(rest)).strip()


def renderer_message_to_openai(
    message: Message, *, used_call_ids: Sequence[str] = ()
) -> OpenAIMessage:
    """Change a parsed assistant message into the OpenAI format.

    These rules apply:

    * Thinking parts become ``reasoning_content``.
    * A tool call keeps the ID that the parser gives. If the call has no ID, or if
      the conversation has this ID already, the call gets a new ID. CAMEL uses the
      ID to connect a tool result to its call. Thus, each ID must occur one time.
    * A tool call that the parser could not read stays as text in ``content``.
      Thus, all text that the model wrote stays in the message.

    Args:
        message: A message that the tinker-cookbook parsing functions returned.
        used_call_ids: The tool call IDs that the conversation has already.

    Returns:
        An assistant message in the OpenAI format.
    """
    content = message.get("content", "")
    texts: list[str] = []
    thoughts: list[str] = []
    if isinstance(content, str):
        texts.append(content)
    else:
        for part in content:
            if part["type"] == "text":
                texts.append(part["text"])
            elif part["type"] == "thinking":
                thoughts.append(part["thinking"])
    text = "".join(texts)

    used = set(used_call_ids)
    tool_calls = []
    for call in message.get("tool_calls", []):
        call_id = call.id
        if not call_id or call_id in used:
            call_id = f"call_{uuid.uuid4().hex[:24]}"
        used.add(call_id)
        tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
        )
    unparsed = [call.raw_text for call in message.get("unparsed_tool_calls", [])]
    if tool_calls:
        # Chat templates put one separator between text and the first call;
        # dropping it here keeps render -> parse -> render stable.
        text = text.rstrip("\n")
    if unparsed:
        text = "\n".join(part for part in [text.rstrip("\n"), *unparsed] if part)

    result: OpenAIMessage = {"role": "assistant", "content": text}
    if thoughts:
        result["reasoning_content"] = "".join(thoughts)
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def assistant_signature(message: Mapping[str, Any], *, include_reasoning: bool = False) -> str:
    """Return a fingerprint of the text and the tool calls of an assistant message.

    The fingerprint ignores the whitespace around the text, the ``<think>`` blocks,
    and the format of the tool arguments. Thus, the copy that CAMEL sends back in
    later requests has the same signature as the response that it came from.

    Args:
        message: An assistant message in the OpenAI format.
        include_reasoning: Also include ``reasoning_content`` in the fingerprint.

    Returns:
        A hex digest.
    """
    raw = message.get("content")
    text = raw if isinstance(raw, str) else _text_of(raw, role="assistant")
    inline, text = split_reasoning(text)
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments", "{}")
        try:
            canonical: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            canonical = arguments
        calls.append([function.get("name"), canonical])
    payload: dict[str, Any] = {"text": text.strip(), "calls": calls}
    if include_reasoning:
        reasoning = message.get("reasoning_content") or message.get("reasoning") or inline
        payload["reasoning"] = (reasoning or "").strip()
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _sampled_tokens(
    message: Mapping[str, Any], *, base_model: str | None, renderer: RendererConfig
) -> list[int] | None:
    """Return the token IDs that the model sampled for ``message``, if they still apply.

    The IDs apply if the same base model and the same renderer made them, and if
    the message did not change after that. A dataset transform, for example, can
    change the message.
    """
    sampled = message.get(SAMPLED_KEY)
    if not isinstance(sampled, Mapping):
        return None
    if base_model is None:
        return None
    if sampled.get("base_model") != base_model or sampled.get("renderer") != renderer:
        logger.warning(
            "sampled tokens come from %s with %s, not %s with %s; re-rendering the turn instead",
            sampled.get("base_model"),
            describe_renderer(sampled.get("renderer")),
            base_model,
            describe_renderer(renderer),
        )
        return None
    if sampled.get("signature") != assistant_signature(message, include_reasoning=True):
        logger.warning("assistant turn was edited after sampling; re-rendering it instead")
        return None
    tokens = sampled.get("token_ids")
    if not isinstance(tokens, list) or not tokens:
        return None
    return [int(t) for t in tokens]


class CheckedExample(NamedTuple):
    """One supervised example and the result of its comparison with inference.

    Attributes:
        model_input: The prompt, then the assistant turn.
        weights: One loss weight for each token. Only the tokens of the turn have a
            weight that is not zero.
        exact: The result of the comparison:

            * ``True``: The example is the same as inference. The prompt has the
              fingerprint that the native transport recorded, and the turn is the
              sampled tokens.
            * ``False``: The prompt is different from the recorded prompt.
            * ``None``: There is no data for a comparison. The record has no
              fingerprint, or the trainer rendered the turn again from text.
    """

    model_input: tinker.ModelInput
    weights: torch.Tensor
    exact: bool | None


def conversation_to_examples(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    renderer: Renderer,
    *,
    base_model: str | None = None,
) -> list[tuple[tinker.ModelInput, torch.Tensor]]:
    """Render a conversation into supervised examples, with loss on the assistant turns.

    Each trainable assistant turn becomes one example. The example contains the
    prompt that the model saw for that turn, then the turn. Only the tokens of the
    turn have a weight that is not zero.

    :func:`render_prompt` makes the prompt from the history, as the native
    transport makes it at inference. Earlier assistant turns lose their reasoning,
    because CAMEL does not send it back to the model. A turn with
    ``"reasoning_sent": True`` keeps its reasoning.

    The turn comes from the token IDs that the model sampled, if the message has
    them and they agree with ``base_model`` and with the settings of ``renderer``.
    The native transport records these IDs. This prevents a difference that a
    second tokenization can cause. If the message has no such IDs, the renderer
    renders the turn again from its text (``render_for_sft``).

    One example for each turn costs more tokens than one sequence for a full
    conversation. But it gives the same prompt as inference for each renderer. This
    includes the renderers that change the history.

    Args:
        messages: The conversation in the OpenAI format. An assistant message with
            ``"trainable": False`` gets no loss.
        tools: Tool definitions in the OpenAI format, or ``None``.
        renderer: The renderer that the model uses at inference.
        base_model: The base model that sampled the conversation. The function
            needs it to use the sampled tokens.

    Returns:
        ``(model_input, weights)`` pairs. The tokens are not yet divided into input
        and target. ``datum_from_model_input_weights`` of tinker-cookbook does that.

    Raises:
        ConversionError: If the renderer cannot express a part of the conversation.
    """
    checked = conversation_to_checked_examples(messages, tools, renderer, base_model=base_model)
    return [(example.model_input, example.weights) for example in checked]


def conversation_to_checked_examples(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    renderer: Renderer,
    *,
    base_model: str | None = None,
) -> list[CheckedExample]:
    """Do the work of :func:`conversation_to_examples` and compare with inference.

    For a turn with sampled tokens, the function makes the prompt again. It
    compares this prompt with the fingerprint that the native transport recorded
    for the call (see :func:`prompt_fingerprint`). If they are different, the model
    would train on a prompt that it did not see. This is not an error if a dataset
    transform changed an earlier message. In all other cases, it is a defect.

    The function takes the arguments of :func:`conversation_to_examples`.

    Returns:
        One :class:`CheckedExample` for each example.
    """
    config = renderer_config(renderer)
    examples: list[CheckedExample] = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant" or message.get(TRAINABLE_KEY, True) is False:
            continue
        history = [
            strip_reasoning(m)
            if m.get("role") == "assistant" and not m.get(REASONING_SENT_KEY)
            else dict(m)
            for m in messages[:index]
        ]
        tokens = _sampled_tokens(message, base_model=base_model, renderer=config)
        if tokens is not None:
            prompt, _ = render_prompt(renderer, history, tools)
            recorded = message[SAMPLED_KEY].get("prompt_sha256")
            model_input = tinker.ModelInput(
                chunks=[*prompt.chunks, tinker.EncodedTextChunk(tokens=tokens)]
            )
            weights = torch.cat([torch.zeros(prompt.length), torch.ones(len(tokens))])
            exact = recorded == prompt_fingerprint(prompt) if recorded else None
            examples.append(CheckedExample(model_input, weights, exact))
            continue
        examples.extend(
            CheckedExample(model_input, weights, None)
            for model_input, weights in _rerendered_examples(renderer, [*history, message], tools)
        )
    return examples


def _rerendered_examples(
    renderer: Renderer,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[tuple[tinker.ModelInput, torch.Tensor]]:
    """Render a conversation from its text, with loss on its last assistant turn."""
    rendered = to_renderer_messages(messages, tools)
    try:
        conversation = tinker_messages_to_sft_message_list(
            rendered, TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        pairs = [
            tml_tinker.training_example_to_tinker_model_input_and_weights(example)
            for example in renderer.render_for_sft(conversation)
        ]
    except (TypeError, ValueError) as exc:
        raise ConversionError(
            f"{describe_renderer(renderer.to_config())} cannot render the conversation: {exc}"
        ) from exc
    return [(model_input, torch.tensor(weights)) for model_input, weights in pairs]
