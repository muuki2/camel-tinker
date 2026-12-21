"""Conversion between OpenAI-format chat messages and tinker-cookbook renderers.

CAMEL agents speak the OpenAI chat format. Tinker models see tokens produced by a
tinker-cookbook :class:`~tinker_cookbook.renderers.Renderer`. Everything that turns
one into the other lives here, so that the native transport (inference) and the
trainer render a conversation through the same code. A mismatch between the two
would silently degrade a fine-tune.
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
from tinker_cookbook.renderers import (
    Message,
    Renderer,
    TextPart,
    ThinkingPart,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    get_renderer,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

__all__ = [
    "REASONING_SENT_KEY",
    "SAMPLED_KEY",
    "TRAINABLE_KEY",
    "CheckedExample",
    "ConversionError",
    "OpenAIMessage",
    "OpenAITool",
    "assistant_signature",
    "conversation_to_checked_examples",
    "conversation_to_examples",
    "load_renderer",
    "prompt_fingerprint",
    "renderer_message_to_openai",
    "resolve_renderer_name",
    "split_reasoning",
    "strip_reasoning",
    "to_renderer_messages",
    "tool_specs_from_openai",
]

OpenAIMessage = dict[str, Any]
"""A chat message in OpenAI Chat Completions format."""

OpenAITool = dict[str, Any]
"""A tool definition in OpenAI Chat Completions format (``{"type": "function", ...}``)."""

TRAINABLE_KEY = "trainable"
"""Optional boolean key on assistant messages; ``False`` excludes the turn from the loss."""

SAMPLED_KEY = "tinker_sampled"
"""Optional key on assistant messages holding the token ids the model sampled.

Its value is a dict with ``token_ids``, ``base_model``, ``renderer``,
``signature`` (see :func:`assistant_signature`) and, if the record has it,
``prompt_sha256`` (see :func:`prompt_fingerprint`). The dataset builder sets it
from native-transport records."""

REASONING_SENT_KEY = "reasoning_sent"
"""Optional boolean key on assistant messages; ``True`` if later requests sent the
turn's reasoning back to the model.

CAMEL does not send reasoning back, so a turn without this key loses its reasoning
when it is part of the history of a later turn. The dataset builder sets the key
for callers that do send it."""

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class ConversionError(ValueError):
    """A message or tool cannot be expressed in the renderer's format."""


def resolve_renderer_name(base_model: str, renderer_name: str | None = None) -> str:
    """Return the renderer name to use for ``base_model``.

    Args:
        base_model: Tinker base model name, for example ``"Qwen/Qwen3.5-4B"``.
        renderer_name: Explicit renderer name. When given it is returned unchanged.

    Returns:
        ``renderer_name`` if given, otherwise the renderer tinker-cookbook recommends
        for the model.
    """
    if renderer_name:
        return renderer_name
    return model_info.get_recommended_renderer_name(base_model)


def load_renderer(base_model: str, renderer_name: str | None = None) -> Renderer:
    """Load the tokenizer for ``base_model`` and build its renderer.

    The tokenizer is downloaded from the Hugging Face Hub on first use (free, no
    Tinker key needed) and cached by tinker-cookbook.

    Args:
        base_model: Tinker base model name, for example ``"Qwen/Qwen3.5-4B"``.
        renderer_name: Renderer to use. Defaults to the one recommended for the model.

    Returns:
        A tinker-cookbook renderer.
    """
    name = resolve_renderer_name(base_model, renderer_name)
    tokenizer = get_tokenizer(base_model)
    return get_renderer(name, tokenizer, model_name=base_model)


def tool_specs_from_openai(tools: Sequence[Mapping[str, Any]]) -> list[ToolSpec]:
    """Convert OpenAI tool definitions to tinker-cookbook tool specs.

    Args:
        tools: Tools in OpenAI format, as CAMEL sends them.

    Returns:
        One :class:`~tinker_cookbook.renderers.ToolSpec` per tool.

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
    """Return the SHA-256 of a prompt's token ids.

    The native transport records it for every call. Training compares it with the
    prompt it rebuilds, which shows whether the model is trained on the prompt it
    saw at inference.

    Args:
        prompt: A text-only model input.

    Returns:
        A hex digest.
    """
    tokens = " ".join(str(int(token)) for token in prompt.to_ints())
    return hashlib.sha256(tokens.encode("ascii")).hexdigest()


def split_reasoning(content: str) -> tuple[str | None, str]:
    """Split ``<think>...</think>`` blocks out of message content.

    Args:
        content: Message text, possibly containing think blocks.

    Returns:
        ``(reasoning, text)``. ``reasoning`` is ``None`` when there was no think block.
    """
    blocks = _THINK_BLOCK.findall(content)
    if not blocks:
        return None, content
    reasoning = "\n".join(block.strip("\n") for block in blocks)
    return reasoning, _THINK_BLOCK.sub("", content).lstrip("\n")


def strip_reasoning(message: Mapping[str, Any]) -> OpenAIMessage:
    """Return a copy of ``message`` without reasoning.

    CAMEL never sends an assistant's earlier reasoning back to the model, so this is
    how assistant turns appear in the history of later requests.
    """
    stripped = dict(message)
    stripped.pop("reasoning_content", None)
    stripped.pop("reasoning", None)
    content = stripped.get("content")
    if isinstance(content, str):
        stripped["content"] = split_reasoning(content)[1]
    return stripped


def _text_of(content: Any, *, role: str) -> str:
    """Flatten OpenAI message content to text."""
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
    renderer: Renderer,
) -> list[Message]:
    """Convert an OpenAI-format conversation to renderer messages.

    A leading system message is merged with the tool definitions through
    ``renderer.create_conversation_prefix_with_tools``. This is the tinker-cookbook
    form of a tool declaration: the function object only, without the OpenAI
    ``{"type": "function"}`` wrapper and without ``strict``. Inference and training
    both use it. Assistant ``reasoning_content`` becomes a thinking part.
    Tool results get their function name from the matching tool call, since some
    renderers need it and CAMEL does not send it.

    Args:
        messages: Messages in OpenAI format.
        tools: Tool definitions in OpenAI format, or ``None``.
        renderer: The renderer that will tokenize the result.

    Returns:
        Messages ready for ``renderer.build_generation_prompt`` or
        ``renderer.build_supervised_example``.

    Raises:
        ConversionError: If a message uses a feature the renderer cannot express,
            such as images, unknown roles, malformed tool calls, or tools with a
            renderer that has no tool-calling format.
    """
    remaining = list(messages)
    converted: list[Message] = []

    system_prompt: str | None = None
    if remaining and remaining[0].get("role") == "system":
        system_prompt = _text_of(remaining[0].get("content"), role="system")
        remaining = remaining[1:]

    if tools:
        try:
            converted.extend(
                renderer.create_conversation_prefix_with_tools(
                    tool_specs_from_openai(tools), system_prompt or ""
                )
            )
        except NotImplementedError as exc:
            raise ConversionError(
                f"renderer {type(renderer).__name__} has no tool-calling format; "
                "use a model and renderer that support tools"
            ) from exc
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


def renderer_message_to_openai(message: Message) -> OpenAIMessage:
    """Convert a parsed assistant message from a renderer to OpenAI format.

    Thinking parts become ``reasoning_content``. Tool calls without an id get a
    fresh one, because CAMEL matches tool results to calls by id. Tool calls the
    renderer could not parse are kept as raw text in ``content``, so nothing the
    model wrote is lost.

    Args:
        message: A message returned by ``renderer.parse_response``.

    Returns:
        An assistant message in OpenAI format.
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

    tool_calls = [
        {
            "id": call.id or f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": call.function.name, "arguments": call.function.arguments},
        }
        for call in message.get("tool_calls", [])
    ]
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
    """Fingerprint an assistant message by what it says and which tools it calls.

    Whitespace around the text, ``<think>`` blocks and the formatting of tool
    arguments are ignored, so the copy CAMEL sends back in later requests has the
    same signature as the response it came from.

    Args:
        message: An assistant message in OpenAI format.
        include_reasoning: Also fingerprint ``reasoning_content``.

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
    message: Mapping[str, Any], *, base_model: str | None, renderer_name: str | None
) -> list[int] | None:
    """Return the token ids the model sampled for ``message``, if they still apply.

    The ids apply when they were produced by the same base model and renderer, and
    the message has not been edited since (for example by a dataset transform).
    """
    sampled = message.get(SAMPLED_KEY)
    if not isinstance(sampled, Mapping):
        return None
    if base_model is None or renderer_name is None:
        return None
    if sampled.get("base_model") != base_model or sampled.get("renderer") != renderer_name:
        logger.warning(
            "sampled tokens come from %s/%s, not %s/%s; re-rendering the turn instead",
            sampled.get("base_model"),
            sampled.get("renderer"),
            base_model,
            renderer_name,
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
    """One supervised example and how it compares with inference.

    Attributes:
        model_input: The prompt followed by the assistant turn.
        weights: One loss weight per token; non-zero on the turn only.
        exact: ``True`` if the example is proven equal to inference: the prompt has
            the fingerprint the native transport recorded, and the turn is the
            sampled tokens. ``False`` if the prompt differs from the recorded one.
            ``None`` if there is nothing to compare with (no recorded fingerprint,
            or a turn that was re-rendered from text).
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
    renderer_name: str | None = None,
) -> list[tuple[tinker.ModelInput, torch.Tensor]]:
    """Render a conversation into supervised examples with loss on assistant turns.

    Each trainable assistant turn becomes one example: the prompt the model saw
    for that turn, followed by the turn itself. Only the turn's own tokens get
    non-zero weight. The prompt is built with ``renderer.build_generation_prompt``
    from the history, exactly as the native transport builds it at inference.
    Earlier assistant turns lose their reasoning, because CAMEL does not send it
    back to the model, unless they carry ``"reasoning_sent": True``.

    The turn itself is taken from the token ids the model sampled when the
    message carries them (the native transport records them) and they match
    ``base_model`` and ``renderer_name``. This avoids re-tokenization drift.
    Otherwise the turn is re-rendered from its text with
    ``renderer.build_supervised_examples``.

    One example per turn costs more tokens than packing a conversation into one
    sequence, but it reproduces the inference-time prompt exactly for every
    renderer, including those that rewrite history.

    Args:
        messages: The conversation in OpenAI format. Assistant messages may carry
            ``"trainable": False`` to be excluded from the loss.
        tools: Tool definitions in OpenAI format, or ``None``.
        renderer: The renderer the model uses at inference.
        base_model: Base model of ``renderer``'s tokenizer; needed to use sampled tokens.
        renderer_name: Registry name of ``renderer``; needed to use sampled tokens.

    Returns:
        ``(model_input, weights)`` pairs, as tinker-cookbook's
        ``build_supervised_example`` returns them.
    """
    checked = conversation_to_checked_examples(
        messages, tools, renderer, base_model=base_model, renderer_name=renderer_name
    )
    return [(example.model_input, example.weights) for example in checked]


def conversation_to_checked_examples(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    renderer: Renderer,
    *,
    base_model: str | None = None,
    renderer_name: str | None = None,
) -> list[CheckedExample]:
    """Do what :func:`conversation_to_examples` does and compare with inference.

    For a turn with sampled tokens, the rebuilt prompt is compared with the
    fingerprint that the native transport recorded for the call (see
    :func:`prompt_fingerprint`). A difference means the model would be trained on
    a prompt it did not see. That is expected after a dataset transform edited an
    earlier message, and is a defect otherwise.

    Takes the arguments of :func:`conversation_to_examples`.

    Returns:
        One :class:`CheckedExample` per example.
    """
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
        tokens = _sampled_tokens(message, base_model=base_model, renderer_name=renderer_name)
        if tokens is not None:
            prompt = renderer.build_generation_prompt(
                to_renderer_messages(history, tools, renderer)
            )
            recorded = message[SAMPLED_KEY].get("prompt_sha256")
            model_input = tinker.ModelInput(
                chunks=[*prompt.chunks, tinker.EncodedTextChunk(tokens=tokens)]
            )
            weights = torch.cat([torch.zeros(prompt.length), torch.ones(len(tokens))])
            exact = recorded == prompt_fingerprint(prompt) if recorded else None
            examples.append(CheckedExample(model_input, weights, exact))
            continue
        rendered = to_renderer_messages([*history, message], tools, renderer)
        examples.extend(
            CheckedExample(model_input, weights, None)
            for model_input, weights in renderer.build_supervised_examples(
                rendered, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
            )
        )
    return examples
