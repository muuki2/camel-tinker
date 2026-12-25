"""Clients with the shape of an OpenAI client that use the Tinker sampling client.

:class:`TinkerChatClient` and :class:`AsyncTinkerChatClient` have the part of the
OpenAI client interface that the OpenAI-compatible backend of CAMEL uses
(``client.chat.completions.create``). They do these steps:

1. They make the prompt from the conversation with a renderer of ``tml-renderers``.
2. They sample with a :class:`tinker.SamplingClient`.
3. They parse the sampled tokens, with the tool calls, into a ``ChatCompletion``.

Each completion has an additional ``tinker`` field. The field contains the
settings of the renderer, the base model, a fingerprint of the prompt, and the
sampled token IDs. The trajectory recorder keeps this field. Thus, the trainer can train
on the tokens that the model wrote. The trainer can also make sure that its
prompt is the prompt that the model saw.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import tinker
from openai.types.chat import ChatCompletion

from .recorder import is_unset
from .rendering import (
    MALFORMED,
    Parser,
    Renderer,
    RendererConfig,
    parse_completion,
    prompt_fingerprint,
    render_prompt,
    renderer_config,
    stop_sequences,
)

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "AsyncTinkerChatClient",
    "SamplingClientLike",
    "TinkerChatClient",
]

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 2048
"""The length of a completion if a request sets no ``max_tokens`` and no
``max_completion_tokens``. Tinker charges for sampled tokens. Thus, the default has a limit."""

# Request fields that need no handling: they have no meaning for a local renderer.
_IGNORED_FIELDS = frozenset(
    {
        "model",
        "parallel_tool_calls",
        "user",
        "metadata",
        "store",
        "extra_headers",
        "extra_query",
    }
)


class SamplingClientLike(Protocol):
    """The part of :class:`tinker.SamplingClient` that the native transport uses."""

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> Any:
        """Start to sample. Return a future that has ``.result()`` and is awaitable."""
        ...


@dataclass(frozen=True)
class _PreparedRequest:
    prompt: tinker.ModelInput
    parser: Parser
    num_samples: int
    params: tinker.SamplingParams
    timeout: float | None
    used_call_ids: tuple[str, ...]
    """The tool call IDs that the conversation of the request has already."""
    caller_stop: bool
    """``True`` if the request has stop sequences of its own."""


class _NativeEngine:
    """The rendering and the parsing that the two clients have in common."""

    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        default_max_tokens: int,
        timeout: float | None,
    ) -> None:
        if default_max_tokens < 1:
            raise ValueError(f"default_max_tokens must be at least 1, got {default_max_tokens}")
        if timeout is not None and not timeout > 0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        self.sampling_client = sampling_client
        self.renderer = renderer
        self.model_name = model_name
        self.base_model = base_model
        self.renderer_config: RendererConfig = renderer_config(renderer)
        self.default_max_tokens = default_max_tokens
        self.timeout = timeout
        self._warned_fields: set[str] = set()

    def _warn_once(self, field: str, message: str, *args: Any) -> None:
        if field not in self._warned_fields:
            self._warned_fields.add(field)
            logger.warning(message, *args)

    def prepare(self, kwargs: Mapping[str, Any]) -> _PreparedRequest:
        # The OpenAI client's "not given" markers mean the same as a missing field.
        request = {key: value for key, value in kwargs.items() if not is_unset(value)}
        messages = request.pop("messages", None)
        if not isinstance(messages, Sequence) or not messages:
            raise ValueError("messages must be a non-empty list")
        tools = request.pop("tools", None) or None

        if request.pop("stream", False):
            raise NotImplementedError(
                "the native Tinker transport does not stream; set stream=False"
            )
        if request.pop("response_format", None) is not None:
            raise NotImplementedError(
                "the native Tinker transport does not support response_format (structured output)"
            )
        tool_choice = request.pop("tool_choice", None)
        if tool_choice not in (None, "auto"):
            raise NotImplementedError(
                f"the native Tinker transport supports tool_choice 'auto' only, got {tool_choice!r}"
            )

        n = request.pop("n", None)
        num_samples = 1 if n is None else int(n)
        if num_samples < 1:
            raise ValueError(f"n must be at least 1, got {n!r}")
        limit, legacy_limit = (
            request.pop("max_completion_tokens", None),
            request.pop("max_tokens", None),
        )
        max_tokens = limit if limit is not None else legacy_limit
        max_tokens = self.default_max_tokens if max_tokens is None else int(max_tokens)
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
        temperature = request.pop("temperature", None)
        top_p = request.pop("top_p", None)
        top_k = request.pop("top_k", None)
        seed = request.pop("seed", None)
        stop = request.pop("stop", None)
        timeout = request.pop("timeout", None)
        if isinstance(timeout, bool) or not isinstance(timeout, int | float):
            timeout = self.timeout  # also for client timeout objects, which Tinker cannot use
        extra_body = request.pop("extra_body", None)
        if extra_body:
            self._warn_once(
                "extra_body",
                "native Tinker transport ignores extra_body (%s). The renderer sets the "
                "chat template: to turn thinking on or off, pass another renderer",
                ", ".join(sorted(map(str, extra_body))) if isinstance(extra_body, Mapping) else "",
            )

        renderer_stops = stop_sequences(self.renderer)
        if stop:
            extra = [stop] if isinstance(stop, str) else list(stop)
            if renderer_stops and not all(isinstance(s, str) for s in renderer_stops):
                raise NotImplementedError(
                    "this renderer stops on token ids; custom string stop sequences are "
                    "not supported by the native Tinker transport"
                )
            stops: list[str] | list[int] = [*map(str, renderer_stops), *extra]
        else:
            stops = renderer_stops

        for field in request:
            if field not in _IGNORED_FIELDS:
                self._warn_once(field, "native Tinker transport ignores request field %r", field)

        prompt, parser = render_prompt(self.renderer, messages, tools)
        used_call_ids = tuple(
            str(call["id"])
            for message in messages
            if isinstance(message, Mapping)
            for call in message.get("tool_calls") or []
            if isinstance(call, Mapping) and call.get("id")
        )
        sampling: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": 1.0 if temperature is None else float(temperature),
            "top_p": 1.0 if top_p is None else float(top_p),
            "seed": None if seed is None else int(seed),
            "stop": stops,
        }
        if top_k is not None:
            sampling["top_k"] = int(top_k)
        return _PreparedRequest(
            prompt=prompt,
            parser=parser,
            num_samples=num_samples,
            params=tinker.SamplingParams(**sampling),
            timeout=None if timeout is None else float(timeout),
            used_call_ids=used_call_ids,
            caller_stop=bool(stop),
        )

    def to_completion(self, prepared: _PreparedRequest, response: Any) -> ChatCompletion:
        choices: list[dict[str, Any]] = []
        token_records: list[dict[str, Any]] = []
        completion_tokens = 0
        for index, sequence in enumerate(response.sequences):
            tokens = [int(t) for t in sequence.tokens]
            completion_tokens += len(tokens)
            # A stop sequence of the caller can end a response before its end token.
            caller_stopped = prepared.caller_stop and sequence.stop_reason == "stop"
            message, termination, unparsed = parse_completion(
                self.renderer,
                prepared.parser,
                tokens,
                used_call_ids=prepared.used_call_ids,
                add_end_token=caller_stopped,
            )
            incomplete = caller_stopped or sequence.stop_reason == "length"
            if termination == MALFORMED and not incomplete:
                logger.warning(
                    "a response of the model did not parse; the text that did not parse "
                    "stays in the content"
                )
            if message.get("tool_calls"):
                finish_reason = "tool_calls"
            elif sequence.stop_reason == "length":
                finish_reason = "length"
            else:
                finish_reason = "stop"
            choices.append({"index": index, "message": message, "finish_reason": finish_reason})
            token_records.append(
                {
                    "token_ids": tokens,
                    "termination": termination,
                    "unparsed_tool_calls": unparsed,
                }
            )

        prompt_tokens = prepared.prompt.length
        return ChatCompletion.model_validate(
            {
                "id": f"chatcmpl-tinker-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model_name,
                "choices": choices,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "tinker": {
                    "base_model": self.base_model,
                    "renderer": self.renderer_config,
                    "prompt_token_count": prompt_tokens,
                    "prompt_sha256": prompt_fingerprint(prepared.prompt),
                    "choices": token_records,
                },
            }
        )


class _Unsupported:
    """Replaces the sections of the OpenAI client that the native transport does not have."""

    def __init__(self, path: str) -> None:
        self._path = path

    def __getattr__(self, name: str) -> Any:
        raise NotImplementedError(
            f"client.{self._path}.{name} is not supported by the native Tinker transport"
        )


class _SyncCompletions:
    def __init__(self, engine: _NativeEngine) -> None:
        self._engine = engine

    def create(self, **kwargs: Any) -> ChatCompletion:
        """Make the prompt, sample, and parse one chat completion (OpenAI-compatible)."""
        prepared = self._engine.prepare(kwargs)
        future = self._engine.sampling_client.sample(
            prompt=prepared.prompt,
            num_samples=prepared.num_samples,
            sampling_params=prepared.params,
        )
        if prepared.timeout is None:
            return self._engine.to_completion(prepared, future.result())
        return self._engine.to_completion(prepared, future.result(timeout=prepared.timeout))


class _AsyncCompletions:
    def __init__(self, engine: _NativeEngine) -> None:
        self._engine = engine

    async def create(self, **kwargs: Any) -> ChatCompletion:
        """Make the prompt, sample, and parse one chat completion (OpenAI-compatible)."""
        prepared = self._engine.prepare(kwargs)
        future = self._engine.sampling_client.sample(
            prompt=prepared.prompt,
            num_samples=prepared.num_samples,
            sampling_params=prepared.params,
        )
        if prepared.timeout is None:
            return self._engine.to_completion(prepared, await future)

        async def wait() -> Any:
            return await future

        response = await asyncio.wait_for(wait(), prepared.timeout)
        return self._engine.to_completion(prepared, response)


class _Chat:
    def __init__(self, completions: Any) -> None:
        self.completions = completions


class _BaseClient:
    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float | None = None,
    ) -> None:
        self._engine = _NativeEngine(
            sampling_client,
            renderer,
            model_name=model_name,
            base_model=base_model,
            default_max_tokens=default_max_tokens,
            timeout=timeout,
        )
        self.beta = _Unsupported("beta")

    @property
    def renderer(self) -> Renderer:
        """The renderer that makes the prompts and parses the responses."""
        return self._engine.renderer

    @property
    def renderer_config(self) -> RendererConfig:
        """The settings of the renderer. Each completion records them."""
        return dict(self._engine.renderer_config)

    @property
    def base_model(self) -> str:
        """The Tinker base model. The renderer must be a renderer for this model."""
        return self._engine.base_model


class TinkerChatClient(_BaseClient):
    """Synchronous client with the shape of an OpenAI client that samples with Tinker.

    Give it to CAMEL as ``ModelFactory.create(..., client=TinkerChatClient(...))``.

    The client supports these request fields: ``messages``, ``tools``,
    ``tool_choice="auto"``, ``n``, ``max_tokens`` or ``max_completion_tokens``,
    ``temperature``, ``top_p``, ``top_k``, ``seed``, ``timeout`` (seconds), and
    ``stop``. ``stop`` operates only with renderers that have strings as stop
    sequences.

    Streaming, ``response_format``, and a forced tool choice raise
    :class:`NotImplementedError`. The client ignores the other fields. For each
    ignored field that can change the output, it logs a warning one time.

    Args:
        sampling_client: A Tinker sampling client for a base model or a checkpoint.
        renderer: The renderer for the base model. It must be the renderer that
            training uses. Each completion records its settings.
        model_name: The name that the completions give: the base model or a
            ``tinker://`` path.
        base_model: The base model. Each completion records it.
        default_max_tokens: The length of a completion if a request sets none.
        timeout: The time in seconds to wait for a response if a request sets no
            ``timeout``. With ``None``, the client waits as long as the Tinker SDK
            waits.

    Raises:
        ValueError: If ``default_max_tokens`` or ``timeout`` is not positive.
    """

    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float | None = None,
    ) -> None:
        super().__init__(
            sampling_client,
            renderer,
            model_name=model_name,
            base_model=base_model,
            default_max_tokens=default_max_tokens,
            timeout=timeout,
        )
        self.chat = _Chat(_SyncCompletions(self._engine))


class AsyncTinkerChatClient(_BaseClient):
    """Asynchronous version of :class:`TinkerChatClient`, with the shape of ``AsyncOpenAI``.

    Give it to CAMEL as ``async_client=``. CAMEL uses it for ``ChatAgent.astep``.
    It takes the same arguments as :class:`TinkerChatClient`.
    """

    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float | None = None,
    ) -> None:
        super().__init__(
            sampling_client,
            renderer,
            model_name=model_name,
            base_model=base_model,
            default_max_tokens=default_max_tokens,
            timeout=timeout,
        )
        self.chat = _Chat(_AsyncCompletions(self._engine))
