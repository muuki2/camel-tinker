"""Make a CAMEL model backend for a Tinker base model or a Tinker checkpoint."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import tinker
from camel.models import BaseModelBackend, ModelFactory
from camel.types import ModelPlatformType
from camel.utils import BaseTokenCounter
from openai import AsyncOpenAI, OpenAI

from .native import DEFAULT_MAX_TOKENS, AsyncTinkerChatClient, SamplingClientLike, TinkerChatClient
from .reasoning import AsyncReasoningClient, ReasoningClient, ReasoningMemory
from .recorder import TrajectoryRecorder
from .rendering import Renderer, load_renderer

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
"""The environment variable that contains the Tinker API key.

camel-tinker reads the key only from this variable, and only for the OpenAI
transport. For the native transport and for training, the Tinker SDK reads the
key. The SDK uses this variable. If the variable is not set, the SDK uses the
credentials that its login stored."""

DEFAULT_OPENAI_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
"""The Tinker OpenAI-compatible endpoint (beta), from the Tinker documentation of 2026-12-18."""

OPENAI_BASE_URL_ENV = "TINKER_OPENAI_BASE_URL"
"""The environment variable that replaces :data:`DEFAULT_OPENAI_BASE_URL`."""


def is_checkpoint_path(model: str) -> bool:
    """Return ``True`` if ``model`` is a Tinker checkpoint path (``tinker://...``)."""
    return model.startswith("tinker://")


class TokenizerTokenCounter(BaseTokenCounter):
    """CAMEL token counter that uses the tokenizer of the model.

    CAMEL uses the counter to keep the context of an agent below its token limit.
    The message counts are approximate. The counter counts the tokens of the
    text, of the reasoning (``reasoning_content``) and of the tool calls of each
    message. Then it adds a fixed number of tokens for each message, for the chat
    template.

    Args:
        tokenizer: The tokenizer of a renderer (``renderer.tokenizer``), with
            ``encode_ordinary`` and ``decode``. A tokenizer of the Hugging Face
            type, with ``encode`` and ``decode``, is also correct.
        per_message_overhead: The number of tokens that the counter adds for each
            message, for the template markers.
        reasoning_memory: The memory of a backend that sends the reasoning back
            (``send_reasoning``). The counter then also counts the reasoning that
            the backend adds to the messages. Without it, CAMEL would count fewer
            tokens than the request has.
    """

    def __init__(
        self,
        tokenizer: Any,
        per_message_overhead: int = 4,
        reasoning_memory: ReasoningMemory | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._overhead = per_message_overhead
        self._reasoning_memory = reasoning_memory

    def count_tokens_from_messages(self, messages: Sequence[Mapping[str, Any]]) -> int:
        """Count the tokens in messages that have the OpenAI format."""
        if self._reasoning_memory is not None:
            messages = self._reasoning_memory.restore(messages)
        total = 0
        for message in messages:
            total += self._overhead
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str):
                total += len(self.encode(reasoning))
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
        """Change ``text`` into token IDs, without special tokens."""
        encode_ordinary = getattr(self._tokenizer, "encode_ordinary", None)
        if encode_ordinary is not None:
            return list(encode_ordinary(text))
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        """Change token IDs into text."""
        return str(self._tokenizer.decode(token_ids))


def create_tinker_model(
    model: str,
    *,
    transport: Transport = "native",
    base_model: str | None = None,
    renderer: Renderer | Mapping[str, Any] | None = None,
    send_reasoning: bool = False,
    model_config_dict: Mapping[str, Any] | None = None,
    recorder: TrajectoryRecorder | None = None,
    agent_id: str | None = None,
    token_counter: BaseTokenCounter | None = None,
    timeout: float | None = None,
    max_retries: int = 3,
    base_url: str | None = None,
    service_client: tinker.ServiceClient | None = None,
    sampling_client: SamplingClientLike | None = None,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
) -> BaseModelBackend:
    """Return a CAMEL model backend that uses a Tinker model.

    The backend is the OpenAI-compatible model of CAMEL. Its client uses one of two
    transports:

    * ``"native"`` (default): The client samples with the ``SamplingClient`` of the
      Tinker SDK. It makes the prompt with the ``tml-renderers`` renderer for the
      base model. :func:`camel_tinker.train` uses the same renderer. The renderer
      parses the tool calls. The records contain the sampled token IDs. Thus, training uses
      the tokens that the model wrote.
    * ``"openai"``: The client connects to the Tinker OpenAI-compatible endpoint
      (beta). The Tinker server applies the chat template, and training renders the
      text again. Thus, the training data can be different from the data that the
      model saw.

    Put the API key in the ``TINKER_API_KEY`` environment variable. The OpenAI
    transport reads the key from this variable. For the native transport, the
    Tinker SDK reads the key. The SDK uses the same variable. If the variable is
    not set, the SDK uses the credentials that its login stored. camel-tinker does
    not write the key to a file or to a log.

    Args:
        model: A base model name (``"Qwen/Qwen3.5-4B"``) or a sampler checkpoint
            path (``"tinker://<run>/sampler_weights/<name>"``).
        transport: ``"native"`` or ``"openai"``.
        base_model: The base model of a checkpoint. If you do not give it, the
            native transport gets it from Tinker. A base model name does not need
            it. The OpenAI transport ignores it.
        renderer: The renderer for the native transport. The default is the
            default renderer of the base model. To use other settings, give a
            renderer of ``tml_renderers.renderers``, for example
            ``Qwen35.disable_thinking()``, or a renderer config, for example
            ``TrainResult.renderer_config``. Use the same renderer for training.
            The OpenAI transport does not accept a renderer, because the Tinker
            server applies the chat template.
        send_reasoning: Send the reasoning of the earlier assistant turns back
            to the model (native transport). CAMEL removes the reasoning from
            the history. With ``True``, the backend remembers the reasoning of
            each response that it gave, and it puts the reasoning into the turn
            again when the turn comes back in a later request. The renderer
            then decides which reasoning stays in the prompt. The records have
            the reasoning in their messages, thus training makes the same
            prompts. The default token counter counts the reasoning also. See
            ``docs/transports.md``. The OpenAI transport does not accept it.
        model_config_dict: Default values for each request, for example
            ``{"temperature": 0.7, "max_tokens": 1024}``.
        recorder: If you give a recorder, it records each request and each
            response.
        agent_id: A fixed agent ID for the recorded calls of this backend.
        token_counter: A CAMEL token counter. The default for the native transport
            uses the tokenizer of the model. The default for the OpenAI transport
            is the tiktoken counter of CAMEL.
        timeout: The time in seconds to wait for one response. For the OpenAI
            transport, the default is the ``MODEL_TIMEOUT`` environment variable
            (a CAMEL convention), or 180. The native transport has no limit of its
            own if you do not give one.
        max_retries: The number of retries for failed requests (OpenAI transport).
            The native transport uses the retries of the Tinker SDK.
        base_url: The OpenAI-compatible endpoint. The default is
            ``TINKER_OPENAI_BASE_URL`` or :data:`DEFAULT_OPENAI_BASE_URL`.
        service_client: A Tinker service client to use (native transport).
        sampling_client: A sampling client to use, so that the backend does not
            make one (native transport). To load a model only one time, give the
            same client to each backend.
        default_max_tokens: The length of a completion if a request sets none
            (native transport). The OpenAI transport ignores it.

    Returns:
        A CAMEL ``BaseModelBackend`` that you can use as ``ChatAgent(model=...)``.

    Raises:
        ValueError: If an argument does not apply to the transport, or if
            ``timeout`` or ``default_max_tokens`` is not positive.
        RuntimeError: If the OpenAI transport has no ``TINKER_API_KEY``.
    """
    config = dict(model_config_dict or {})
    client: Any
    async_client: Any
    memory = ReasoningMemory() if send_reasoning else None
    if transport == "native":
        if base_url is not None:
            raise ValueError("base_url applies to the 'openai' transport only")
        client, async_client, counter = _native_clients(
            model,
            base_model=base_model,
            renderer=renderer,
            service_client=service_client,
            sampling_client=sampling_client,
            default_max_tokens=default_max_tokens,
            timeout=timeout,
            reasoning_memory=memory,
        )
        token_counter = token_counter or counter
    elif transport == "openai":
        if service_client is not None or sampling_client is not None or renderer is not None:
            raise ValueError(
                "service_client, sampling_client and renderer apply to the 'native' transport only"
            )
        if send_reasoning:
            raise ValueError("send_reasoning applies to the 'native' transport only")
        client, async_client = _openai_clients(base_url, timeout=timeout, max_retries=max_retries)
    else:
        raise ValueError(f"unknown transport {transport!r}; use 'native' or 'openai'")

    if recorder is not None:
        client = recorder.wrap(client, agent_id=agent_id, transport=transport)
        async_client = recorder.wrap(
            async_client, agent_id=agent_id, transport=transport, asynchronous=True
        )
    if memory is not None:
        # Around the recorder: a record then has the messages as the model got them.
        client = ReasoningClient(client, memory)
        async_client = AsyncReasoningClient(async_client, memory)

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
    renderer: Renderer | Mapping[str, Any] | None,
    service_client: tinker.ServiceClient | None,
    sampling_client: SamplingClientLike | None,
    default_max_tokens: int,
    timeout: float | None,
    reasoning_memory: ReasoningMemory | None = None,
) -> tuple[TinkerChatClient, AsyncTinkerChatClient, BaseTokenCounter]:
    # Checked here, before a sampling client is created on Tinker.
    if default_max_tokens < 1:
        raise ValueError(f"default_max_tokens must be at least 1, got {default_max_tokens}")
    if timeout is not None and not timeout > 0:
        raise ValueError(f"timeout must be positive, got {timeout}")

    checkpoint = is_checkpoint_path(model)
    if base_model is None and not checkpoint:
        base_model = model
    # Made here if possible, before a sampling client is created on Tinker. Thus, a
    # model without a renderer stops the call before it uses the service.
    loaded: Renderer | None = None
    if renderer is not None or base_model is not None:
        loaded = load_renderer(base_model or model, renderer)

    if sampling_client is None:
        service = service_client or tinker.ServiceClient()
        future = (
            service.create_sampling_client(model_path=model)
            if checkpoint
            else service.create_sampling_client(base_model=model)
        )
        sampling_client = future.result()

    if base_model is None:
        get_base_model = getattr(sampling_client, "get_base_model", None)
        if get_base_model is None:
            raise ValueError("pass base_model for a checkpoint path")
        base_model = str(get_base_model())
    if loaded is None:
        loaded = load_renderer(base_model)

    shared: dict[str, Any] = {
        "model_name": model,
        "base_model": base_model,
        "default_max_tokens": default_max_tokens,
        "timeout": timeout,
    }
    return (
        TinkerChatClient(sampling_client, loaded, **shared),
        AsyncTinkerChatClient(sampling_client, loaded, **shared),
        TokenizerTokenCounter(loaded.tokenizer, reasoning_memory=reasoning_memory),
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
