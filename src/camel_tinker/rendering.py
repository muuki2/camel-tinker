"""Conversion between chat messages in the OpenAI format and tinker-cookbook renderers.

CAMEL agents use the OpenAI chat format. A Tinker model gets tokens that a
tinker-cookbook :class:`~tinker_cookbook.renderers.Renderer` makes. All code that
changes one into the other is in this module. Thus, the native transport
(inference) and the trainer render a conversation with the same code. If the two
were different, the trained model would be worse, and no error would tell you.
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
"""An optional boolean key on assistant messages. ``False`` removes the turn from the loss."""

SAMPLED_KEY = "tinker_sampled"
"""An optional key on assistant messages. It contains the token IDs that the model sampled.

Its value is a dict with ``token_ids``, ``base_model``, ``renderer``, and
``signature`` (see :func:`assistant_signature`). If the record has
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


def resolve_renderer_name(base_model: str, renderer_name: str | None = None) -> str:
    """Return the renderer name to use for ``base_model``.

    Args:
        base_model: A Tinker base model name, for example ``"Qwen/Qwen3.5-4B"``.
        renderer_name: A renderer name. If you give it, the function returns it
            without a change.

    Returns:
        ``renderer_name`` if you give it. If not, the renderer that tinker-cookbook
        recommends for the model.
    """
    if renderer_name:
        return renderer_name
    # tinker-cookbook 0.9 gives this function through a module ``__getattr__``, so a
    # type checker sees ``Any``. The annotation keeps the type.
    recommended: str = model_info.get_recommended_renderer_name(base_model)
    return recommended


def load_renderer(base_model: str, renderer_name: str | None = None) -> Renderer:
    """Load the tokenizer for ``base_model`` and make its renderer.

    At the first use, the tokenizer comes from the Hugging Face Hub. This download
    is free and does not need a Tinker key. tinker-cookbook keeps the tokenizer in
    a cache.

    Args:
        base_model: A Tinker base model name, for example ``"Qwen/Qwen3.5-4B"``.
        renderer_name: The renderer to use. The default is the renderer that
            tinker-cookbook recommends for the model.

    Returns:
        A tinker-cookbook renderer.
    """
    name = resolve_renderer_name(base_model, renderer_name)
    tokenizer = get_tokenizer(base_model)
    return get_renderer(name, tokenizer, model_name=base_model)


def tool_specs_from_openai(tools: Sequence[Mapping[str, Any]]) -> list[ToolSpec]:
    """Change OpenAI tool definitions into tinker-cookbook tool specifications.

    Args:
        tools: Tools in the OpenAI format, as CAMEL sends them.

    Returns:
        One :class:`~tinker_cookbook.renderers.ToolSpec` for each tool.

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
    renderer: Renderer,
) -> list[Message]:
    """Change a conversation in the OpenAI format into renderer messages.

    These rules apply:

    * If there are tools, ``renderer.create_conversation_prefix_with_tools`` makes
      the start of the conversation. It puts the tool definitions and the text of
      the first system message together. This is the tinker-cookbook form of a tool
      declaration. It contains the function object only. It does not contain the
      OpenAI ``{"type": "function"}`` wrapper or ``strict``. Inference and training
      use the same form.
    * If there are no tools, the first system message stays as it is.
    * The ``reasoning_content`` of an assistant message becomes a thinking part.
    * A tool result gets its function name from the tool call that has the same ID.
      Some renderers need the name, and CAMEL does not send it.

    Args:
        messages: Messages in the OpenAI format.
        tools: Tool definitions in the OpenAI format, or ``None``.
        renderer: The renderer that makes the tokens from the result.

    Returns:
        Messages for ``renderer.build_generation_prompt`` or
        ``renderer.build_supervised_example``.

    Raises:
        ConversionError: If the renderer cannot express a part of a message.
            Examples are images, unknown roles, malformed tool calls, and tools
            with a renderer that has no format for tool calls.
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
    """Change a parsed assistant message from a renderer into the OpenAI format.

    These rules apply:

    * Thinking parts become ``reasoning_content``.
    * A tool call without an ID gets a new ID, because CAMEL uses the ID to connect
      a tool result to its call.
    * A tool call that the renderer could not parse stays as text in ``content``.
      Thus, all text that the model wrote stays in the message.

    Args:
        message: A message that ``renderer.parse_response`` returned.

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
    message: Mapping[str, Any], *, base_model: str | None, renderer_name: str | None
) -> list[int] | None:
    """Return the token IDs that the model sampled for ``message``, if they still apply.

    The IDs apply if the same base model and the same renderer made them, and if
    the message did not change after that. A dataset transform, for example, can
    change the message.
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
    renderer_name: str | None = None,
) -> list[tuple[tinker.ModelInput, torch.Tensor]]:
    """Render a conversation into supervised examples, with loss on the assistant turns.

    Each trainable assistant turn becomes one example. The example contains the
    prompt that the model saw for that turn, then the turn. Only the tokens of the
    turn have a weight that is not zero.

    ``renderer.build_generation_prompt`` makes the prompt from the history, as the
    native transport makes it at inference. Earlier assistant turns lose their
    reasoning, because CAMEL does not send it back to the model. A turn with
    ``"reasoning_sent": True`` keeps its reasoning.

    The turn comes from the token IDs that the model sampled, if the message has
    them and they agree with ``base_model`` and ``renderer_name``. The native
    transport records these IDs. This prevents a difference that a second
    tokenization can cause. If the message has no such IDs,
    ``renderer.build_supervised_examples`` renders the turn again from its text.

    One example for each turn costs more tokens than one sequence for a full
    conversation. But it gives the same prompt as inference for each renderer. This
    includes the renderers that change the history.

    Args:
        messages: The conversation in the OpenAI format. An assistant message with
            ``"trainable": False`` gets no loss.
        tools: Tool definitions in the OpenAI format, or ``None``.
        renderer: The renderer that the model uses at inference.
        base_model: The base model of the tokenizer of ``renderer``. The function
            needs it to use the sampled tokens.
        renderer_name: The registry name of ``renderer``. The function needs it to
            use the sampled tokens.

    Returns:
        ``(model_input, weights)`` pairs, as ``build_supervised_example`` of
        tinker-cookbook returns them.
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
