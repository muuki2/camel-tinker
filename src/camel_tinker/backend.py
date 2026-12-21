"""Create a CAMEL model backend for a Tinker base model or checkpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import tinker
from camel.models import BaseModelBackend, ModelFactory
from camel.types import ModelPlatformType
from camel.utils import BaseTokenCounter
from openai import AsyncOpenAI, OpenAI
from tinker_cookbook.renderers import Renderer

from .native import DEFAULT_MAX_TOKENS, AsyncTinkerChatClient, SamplingClientLike, TinkerChatClient
from .recorder import TrajectoryRecorder
from .rendering import load_renderer, resolve_renderer_name

__all__ = [
    "API_KEY_ENV",
    "DEFAULT_OPENAI_BASE_URL",
    "OPENAI_BASE_URL_ENV",
    "TokenizerTokenCounter",
    "Transport",
    "create_tinker_model",
    "is_checkpoint_path",
]

Transport = Literal["native", "openai"]
"""How the backend reaches Tinker: the native SDK or the OpenAI-compatible endpoint."""

API_KEY_ENV = "TINKER_API_KEY"
"""Environment variable holding the Tinker API key.

camel-tinker reads the key from this variable only, and only for the OpenAI
transport. For the native transport and for training, the Tinker SDK finds the key
itself: in this variable, or else in the credentials that its own login stored."""

DEFAULT_OPENAI_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
"""Tinker's OpenAI-compatible endpoint (beta), as documented on 2026-12-18."""

OPENAI_BASE_URL_ENV = "TINKER_OPENAI_BASE_URL"
"""Environment variable that overrides :data:`DEFAULT_OPENAI_BASE_URL`."""


def is_checkpoint_path(model: str) -> bool:
    """Return whether ``model`` is a Tinker checkpoint path (``tinker://...``)."""
    return model.startswith("tinker://")


class TokenizerTokenCounter(BaseTokenCounter):
    """CAMEL token counter that uses the model's own tokenizer.

    CAMEL uses the counter to keep an agent's context within its token limit.
    Message counts are approximate: the text of each message and its tool calls
    is tokenized, plus a fixed overhead per message for the chat template.

    Args:
        tokenizer: A Hugging Face-style tokenizer with ``encode`` and ``decode``.
        per_message_overhead: Tokens added per message for template markers.
    """

    def __init__(self, tokenizer: Any, per_message_overhead: int = 4) -> None:
        self._tokenizer = tokenizer
        self._overhead = per_message_overhead

    def count_tokens_from_messages(self, messages: Sequence[Mapping[str, Any]]) -> int:
        """Count tokens in OpenAI-format messages."""
        total = 0
        for message in messages:
            total += self._overhead
            content = message.get("content")
            if isinstance(content, str):
                total += len(self.encode(content))
            elif isinstance(content, Sequence):
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") == "text":
                        total += len(self.encode(str(part.get("text", ""))))
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                total += len(self.encode(str(function.get("name", ""))))
                total += len(self.encode(str(function.get("arguments", ""))))
        return total

    def encode(self, text: str) -> list[int]:
        """Tokenize ``text`` without special tokens."""
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        """Turn token ids back into text."""
        return str(self._tokenizer.decode(token_ids))


def create_tinker_model(
    model: str,
    *,
    transport: Transport = "native",
    base_model: str | None = None,
    renderer_name: str | None = None,
    model_config_dict: Mapping[str, Any] | None = None,
    recorder: TrajectoryRecorder | None = None,
    agent_id: str | None = None,
    token_counter: BaseTokenCounter | None = None,
    timeout: float | None = None,
    max_retries: int = 3,
    base_url: str | None = None,
    service_client: tinker.ServiceClient | None = None,
    sampling_client: SamplingClientLike | None = None,
    renderer: Renderer | None = None,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
) -> BaseModelBackend:
    """Return a CAMEL model backend that runs on a Tinker model.

    The backend is CAMEL's OpenAI-compatible model with a client for one of two
    transports:

    * ``"native"`` (default): samples with the Tinker SDK's ``SamplingClient`` and
      renders messages with the tinker-cookbook renderer for the base model, the
      same renderer :func:`camel_tinker.train` uses. Tool calls are parsed by the
      renderer. Records include the sampled token ids, so training uses exactly
      what the model produced.
    * ``"openai"``: CAMEL talks to Tinker's OpenAI-compatible endpoint (beta).
      Tinker applies the chat template server-side, and training re-renders text,
      so it can drift from what the model saw.

    Set the API key in the ``TINKER_API_KEY`` environment variable. The OpenAI
    transport needs it there. The native transport leaves the key to the Tinker
    SDK, which reads the same variable and otherwise uses the credentials its own
    login stored. camel-tinker never writes the key to a file or a log.

    Args:
        model: A base model name (``"Qwen/Qwen3.5-4B"``) or a sampler checkpoint path
            (``"tinker://<run>/sampler_weights/<name>"``).
        transport: ``"native"`` or ``"openai"``.
        base_model: Base model of a checkpoint. Native transport: looked up from
            Tinker when omitted. Not needed for a base model name. The OpenAI
            transport ignores it.
        renderer_name: Renderer to use (native transport). Defaults to the one
            tinker-cookbook recommends for the base model; must match training.
            The OpenAI transport ignores it: Tinker applies the chat template.
        model_config_dict: Request defaults passed to every call, for example
            ``{"temperature": 0.7, "max_tokens": 1024}``.
        recorder: If given, every request and response is recorded.
        agent_id: Fixed agent id for recorded calls through this backend.
        token_counter: CAMEL token counter. Native default: the model's tokenizer.
            OpenAI default: CAMEL's (tiktoken-based) counter.
        timeout: Seconds to wait for one response. OpenAI transport: defaults to
            the ``MODEL_TIMEOUT`` environment variable (CAMEL's convention), else
            180. Native transport: no limit of its own when omitted.
        max_retries: Retries for failed requests (OpenAI transport). The native
            transport uses the retries of the Tinker SDK.
        base_url: OpenAI-compatible endpoint. Defaults to ``TINKER_OPENAI_BASE_URL``
            or :data:`DEFAULT_OPENAI_BASE_URL`.
        service_client: Tinker service client to reuse (native transport).
        sampling_client: Sampling client to reuse instead of creating one
            (native transport). Share one across backends to avoid reloading.
        renderer: Renderer to use instead of loading one (native transport);
            requires ``renderer_name`` and ``base_model``.
        default_max_tokens: Completion length when a request sets none (native
            transport). The OpenAI transport ignores it.

    Returns:
        A CAMEL ``BaseModelBackend`` usable as ``ChatAgent(model=...)``.

    Raises:
        ValueError: On arguments that do not fit the transport, or a
            ``timeout`` or ``default_max_tokens`` that is not positive.
        RuntimeError: If the OpenAI transport is used without ``TINKER_API_KEY``.
    """
    config = dict(model_config_dict or {})
    client: Any
    async_client: Any
    if transport == "native":
        if base_url is not None:
            raise ValueError("base_url applies to the 'openai' transport only")
        client, async_client, counter = _native_clients(
            model,
            base_model=base_model,
            renderer_name=renderer_name,
            service_client=service_client,
            sampling_client=sampling_client,
            renderer=renderer,
            default_max_tokens=default_max_tokens,
            timeout=timeout,
        )
        token_counter = token_counter or counter
    elif transport == "openai":
        if service_client is not None or sampling_client is not None or renderer is not None:
            raise ValueError(
                "service_client, sampling_client and renderer apply to the 'native' transport only"
            )
        client, async_client = _openai_clients(base_url, timeout=timeout, max_retries=max_retries)
    else:
        raise ValueError(f"unknown transport {transport!r}; use 'native' or 'openai'")

    if recorder is not None:
        client = recorder.wrap(client, agent_id=agent_id, transport=transport)
        async_client = recorder.wrap(
            async_client, agent_id=agent_id, transport=transport, asynchronous=True
        )

    backend: BaseModelBackend = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
        model_type=model,
        model_config_dict=config,
        token_counter=token_counter,
        timeout=timeout,
        max_retries=max_retries,
        client=client,
        async_client=async_client,
    )
    return backend


def _native_clients(
    model: str,
    *,
    base_model: str | None,
    renderer_name: str | None,
    service_client: tinker.ServiceClient | None,
    sampling_client: SamplingClientLike | None,
    renderer: Renderer | None,
    default_max_tokens: int,
    timeout: float | None,
) -> tuple[TinkerChatClient, AsyncTinkerChatClient, BaseTokenCounter]:
    if renderer is not None and (renderer_name is None or base_model is None):
        raise ValueError("pass renderer_name and base_model together with renderer")
    # Checked here, before a sampling client is created on Tinker.
    if default_max_tokens < 1:
        raise ValueError(f"default_max_tokens must be at least 1, got {default_max_tokens}")
    if timeout is not None and not timeout > 0:
        raise ValueError(f"timeout must be positive, got {timeout}")

    checkpoint = is_checkpoint_path(model)
    if sampling_client is None:
        service = service_client or tinker.ServiceClient()
        future = (
            service.create_sampling_client(model_path=model)
            if checkpoint
            else service.create_sampling_client(base_model=model)
        )
        sampling_client = future.result()

    if base_model is None:
        if checkpoint:
            get_base_model = getattr(sampling_client, "get_base_model", None)
            if get_base_model is None:
                raise ValueError("pass base_model for a checkpoint path")
            base_model = str(get_base_model())
        else:
            base_model = model

    name = resolve_renderer_name(base_model, renderer_name)
    if renderer is None:
        renderer = load_renderer(base_model, name)

    shared: dict[str, Any] = {
        "model_name": model,
        "base_model": base_model,
        "renderer_name": name,
        "default_max_tokens": default_max_tokens,
        "timeout": timeout,
    }
    return (
        TinkerChatClient(sampling_client, renderer, **shared),
        AsyncTinkerChatClient(sampling_client, renderer, **shared),
        TokenizerTokenCounter(renderer.tokenizer),
    )


def _openai_clients(
    base_url: str | None, *, timeout: float | None, max_retries: int
) -> tuple[OpenAI, AsyncOpenAI]:
    api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"set {API_KEY_ENV} to use the 'openai' transport")
    url = base_url or os.environ.get(OPENAI_BASE_URL_ENV) or DEFAULT_OPENAI_BASE_URL
    seconds = timeout if timeout is not None else float(os.environ.get("MODEL_TIMEOUT", 180))
    kwargs: dict[str, Any] = {
        "base_url": url,
        "api_key": api_key,
        "timeout": seconds,
        "max_retries": max_retries,
    }
    return OpenAI(**kwargs), AsyncOpenAI(**kwargs)
