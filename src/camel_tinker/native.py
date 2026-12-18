"""OpenAI-client-shaped wrapper around Tinker's native sampling client.

:class:`TinkerChatClient` and :class:`AsyncTinkerChatClient` implement the part of
the OpenAI client interface that CAMEL's OpenAI-compatible backend uses
(``client.chat.completions.create``). They render the conversation with a
tinker-cookbook renderer, sample with a :class:`tinker.SamplingClient`, and parse
the sampled tokens, including tool calls, back into a ``ChatCompletion``.

Each completion carries an extra ``tinker`` field with the renderer name, the base
model and the exact sampled token ids. The trajectory recorder stores it so the
trainer can train on exactly the tokens the model produced.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import tinker
from openai.types.chat import ChatCompletion
from tinker_cookbook.exceptions import RendererError
from tinker_cookbook.renderers import ParseTermination, Renderer

from .rendering import renderer_message_to_openai, to_renderer_messages

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "AsyncTinkerChatClient",
    "SamplingClientLike",
    "TinkerChatClient",
]

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 2048
"""Completion length used when a request sets neither ``max_tokens`` nor
``max_completion_tokens``. Tinker bills sampled tokens, so the default is finite."""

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
        "extra_body",
        "timeout",
    }
)


class SamplingClientLike(Protocol):
    """The subset of :class:`tinker.SamplingClient` the native transport uses."""

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> Any:
        """Start sampling; return a future with ``.result()`` that is also awaitable."""
        ...


@dataclass(frozen=True)
class _PreparedRequest:
    prompt: tinker.ModelInput
    num_samples: int
    params: tinker.SamplingParams


class _NativeEngine:
    """Rendering and parsing shared by the sync and async clients."""

    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        renderer_name: str,
        default_max_tokens: int,
    ) -> None:
        self.sampling_client = sampling_client
        self.renderer = renderer
        self.model_name = model_name
        self.base_model = base_model
        self.renderer_name = renderer_name
        self.default_max_tokens = default_max_tokens
        self._warned_fields: set[str] = set()

    def prepare(self, kwargs: Mapping[str, Any]) -> _PreparedRequest:
        request = dict(kwargs)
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

        num_samples = int(request.pop("n", None) or 1)
        max_tokens = request.pop("max_completion_tokens", None) or request.pop("max_tokens", None)
        request.pop("max_tokens", None)
        temperature = request.pop("temperature", None)
        top_p = request.pop("top_p", None)
        seed = request.pop("seed", None)
        stop = request.pop("stop", None)

        renderer_stops = self.renderer.get_stop_sequences()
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
            if field not in _IGNORED_FIELDS and field not in self._warned_fields:
                self._warned_fields.add(field)
                logger.warning("native Tinker transport ignores request field %r", field)

        rendered = to_renderer_messages(messages, tools, self.renderer)
        prompt = self.renderer.build_generation_prompt(rendered)
        params = tinker.SamplingParams(
            max_tokens=int(max_tokens or self.default_max_tokens),
            temperature=1.0 if temperature is None else float(temperature),
            top_p=1.0 if top_p is None else float(top_p),
            seed=None if seed is None else int(seed),
            stop=stops,
        )
        return _PreparedRequest(prompt=prompt, num_samples=num_samples, params=params)

    def _parse(self, tokens: list[int]) -> tuple[dict[str, Any], ParseTermination | None, int]:
        """Parse sampled tokens; also return the number of unparseable tool calls."""
        try:
            message, termination = self.renderer.parse_response(tokens)
        except RendererError as exc:
            logger.warning("renderer could not parse a response (%s); returning raw text", exc)
            text = str(self.renderer.tokenizer.decode(tokens))
            return {"role": "assistant", "content": text}, None, 0
        unparsed = len(message.get("unparsed_tool_calls", []))
        return renderer_message_to_openai(message), termination, unparsed

    def to_completion(self, prepared: _PreparedRequest, response: Any) -> ChatCompletion:
        choices: list[dict[str, Any]] = []
        token_records: list[dict[str, Any]] = []
        completion_tokens = 0
        for index, sequence in enumerate(response.sequences):
            tokens = [int(t) for t in sequence.tokens]
            completion_tokens += len(tokens)
            message, termination, unparsed = self._parse(tokens)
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
                    # None: the renderer raised while parsing.
                    "termination": None if termination is None else str(termination),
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
                    "renderer": self.renderer_name,
                    "prompt_token_count": prompt_tokens,
                    "choices": token_records,
                },
            }
        )


class _Unsupported:
    """Stands in for OpenAI client sections the native transport does not offer."""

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
        """Render, sample and parse one chat completion (OpenAI-compatible)."""
        prepared = self._engine.prepare(kwargs)
        future = self._engine.sampling_client.sample(
            prompt=prepared.prompt,
            num_samples=prepared.num_samples,
            sampling_params=prepared.params,
        )
        return self._engine.to_completion(prepared, future.result())


class _AsyncCompletions:
    def __init__(self, engine: _NativeEngine) -> None:
        self._engine = engine

    async def create(self, **kwargs: Any) -> ChatCompletion:
        """Render, sample and parse one chat completion (OpenAI-compatible)."""
        prepared = self._engine.prepare(kwargs)
        future = self._engine.sampling_client.sample(
            prompt=prepared.prompt,
            num_samples=prepared.num_samples,
            sampling_params=prepared.params,
        )
        return self._engine.to_completion(prepared, await future)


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
        renderer_name: str,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._engine = _NativeEngine(
            sampling_client,
            renderer,
            model_name=model_name,
            base_model=base_model,
            renderer_name=renderer_name,
            default_max_tokens=default_max_tokens,
        )
        self.beta = _Unsupported("beta")

    @property
    def renderer(self) -> Renderer:
        """The renderer used to build prompts and parse responses."""
        return self._engine.renderer

    @property
    def renderer_name(self) -> str:
        """Name of the renderer, as passed to ``tinker_cookbook.renderers.get_renderer``."""
        return self._engine.renderer_name

    @property
    def base_model(self) -> str:
        """The Tinker base model whose tokenizer the renderer uses."""
        return self._engine.base_model


class TinkerChatClient(_BaseClient):
    """Synchronous OpenAI-shaped client that samples with Tinker's native API.

    Pass it to CAMEL as ``ModelFactory.create(..., client=TinkerChatClient(...))``.
    Supported request fields: ``messages``, ``tools``, ``tool_choice="auto"``,
    ``n``, ``max_tokens``/``max_completion_tokens``, ``temperature``, ``top_p``,
    ``seed`` and ``stop`` (only with renderers whose stop sequences are strings).
    Streaming, ``response_format`` and forced tool choice raise
    :class:`NotImplementedError`.

    Args:
        sampling_client: A Tinker sampling client for a base model or checkpoint.
        renderer: The renderer for the base model; must be the one used in training.
        model_name: Name reported in completions (base model or ``tinker://`` path).
        base_model: Base model whose tokenizer the renderer uses.
        renderer_name: The renderer's registry name, recorded with each completion.
        default_max_tokens: Completion length when a request does not set one.
    """

    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        renderer_name: str,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        super().__init__(
            sampling_client,
            renderer,
            model_name=model_name,
            base_model=base_model,
            renderer_name=renderer_name,
            default_max_tokens=default_max_tokens,
        )
        self.chat = _Chat(_SyncCompletions(self._engine))


class AsyncTinkerChatClient(_BaseClient):
    """Asynchronous counterpart of :class:`TinkerChatClient` (``AsyncOpenAI``-shaped).

    Pass it to CAMEL as ``async_client=``; CAMEL uses it for ``ChatAgent.astep``.
    Takes the same arguments as :class:`TinkerChatClient`.
    """

    def __init__(
        self,
        sampling_client: SamplingClientLike,
        renderer: Renderer,
        *,
        model_name: str,
        base_model: str,
        renderer_name: str,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        super().__init__(
            sampling_client,
            renderer,
            model_name=model_name,
            base_model=base_model,
            renderer_name=renderer_name,
            default_max_tokens=default_max_tokens,
        )
        self.chat = _Chat(_AsyncCompletions(self._engine))
