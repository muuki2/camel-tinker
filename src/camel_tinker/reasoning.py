"""Send the reasoning of earlier assistant turns back to the model.

A model with reasoning writes its reasoning before each response. CAMEL removes
the reasoning of a turn when it sends the history to the model. Thus, a CAMEL
agent does not see its earlier reasoning, and each request has a prompt that
the model did not write itself.

The classes of this module put the reasoning back:

* A :class:`ReasoningMemory` remembers the reasoning of each response.
* A :class:`ReasoningClient` wraps a client that has the shape of an OpenAI
  client. Before each request, it adds the reasoning to the assistant turns
  that the memory knows. After each response, it gives the reasoning of the
  response to the memory.

``create_tinker_model(..., send_reasoning=True)`` does this for you. The
renderer of the model then decides which reasoning stays in the prompt. See
``docs/transports.md``.

The memory identifies a turn by the conversation before it and by its text and
its tool calls. Thus, two turns with the same text get their own reasoning: for
example, two calls of the same tool with the same arguments in one conversation.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from .dataset import _message_signature
from .recorder import is_unset
from .rendering import OpenAIMessage, split_reasoning

__all__ = [
    "DEFAULT_MAX_TURNS",
    "AsyncReasoningClient",
    "ReasoningClient",
    "ReasoningMemory",
]

DEFAULT_MAX_TURNS = 10_000
"""The number of turns that a :class:`ReasoningMemory` keeps by default."""


def _has_reasoning(message: Mapping[str, Any]) -> bool:
    """Return ``True`` if an assistant message has its reasoning already."""
    if message.get("reasoning_content") or message.get("reasoning"):
        return True
    content = message.get("content")
    return isinstance(content, str) and split_reasoning(content)[0] is not None


def _add(state: Any, message: Any) -> str:
    """Add one message to the hash of a conversation and return the hash.

    The hash has the role, the text and the tool calls of each message. It does
    not have the reasoning. Thus, a turn has the same hash with its reasoning and
    without it.
    """
    try:
        signature: Any = _message_signature(message)
    except (AttributeError, TypeError, ValueError):
        # A message that is not in the OpenAI format. It is a part of the conversation.
        signature = repr(message)
    state.update(json.dumps(signature, sort_keys=True, default=str).encode("utf-8"))
    state.update(b"\x00")
    return str(state.hexdigest())


class ReasoningMemory:
    """The reasoning of the responses of a model, for later requests.

    Each thread can use a memory safely. A sync client and an async client can
    have one memory in common. Then a turn that one of them made gets its
    reasoning back in a request of the other.

    Args:
        max_turns: The largest number of turns that the memory keeps. If the
            memory is full, it removes the turn that it did not use for the
            longest time. Each request uses all turns of its conversation. Thus,
            the memory removes the turns of old conversations first.
    """

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be at least 1, got {max_turns}")
        self._max_turns = max_turns
        self._turns: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)

    def restore(self, messages: Sequence[Mapping[str, Any]]) -> list[OpenAIMessage]:
        """Return the messages with the reasoning of the turns that the memory knows.

        The function changes only an assistant turn that has no reasoning and
        that came from a response that the memory remembers. A turn gets its
        reasoning only in the conversation that the response continued.

        Args:
            messages: The messages of a request, in the OpenAI format.

        Returns:
            A new list. A message that gets reasoning is a copy. The function
            does not change ``messages``.
        """
        return self._restore(messages)[0]

    def remember(self, messages: Sequence[Mapping[str, Any]], response: Mapping[str, Any]) -> None:
        """Keep the reasoning of ``response``, which continued ``messages``.

        Args:
            messages: The messages of the request.
            response: The assistant message that the model gave. The function
                does nothing if it has no ``reasoning_content``.
        """
        self._remember(self._restore(messages)[1], response)

    def _restore(self, messages: Sequence[Any]) -> tuple[list[OpenAIMessage], Any]:
        """Do the work of :meth:`restore`. Also return the hash of the conversation."""
        state = hashlib.sha256()
        restored: list[OpenAIMessage] = list(messages)
        for index, message in enumerate(messages):
            key = _add(state, message)
            if not isinstance(message, Mapping) or message.get("role") != "assistant":
                continue
            if _has_reasoning(message):
                continue
            with self._lock:
                reasoning = self._turns.get(key)
                if reasoning is not None:
                    self._turns.move_to_end(key)
            if reasoning is not None:
                restored[index] = {**message, "reasoning_content": reasoning}
        return restored, state

    def _remember(self, state: Any, response: Mapping[str, Any]) -> None:
        reasoning = response.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning:
            return
        key = _add(state.copy(), response)
        with self._lock:
            self._turns[key] = reasoning
            self._turns.move_to_end(key)
            while len(self._turns) > self._max_turns:
                self._turns.popitem(last=False)


def _response_messages(response: Any) -> list[Mapping[str, Any]]:
    """Return the assistant message of each choice of a chat completion."""
    dump: Any = response
    if isinstance(response, BaseModel):
        dump = response.model_dump(exclude_none=True)
    if not isinstance(dump, Mapping):
        return []
    messages = []
    for choice in dump.get("choices") or []:
        message = choice.get("message") if isinstance(choice, Mapping) else None
        if isinstance(message, Mapping):
            messages.append(message)
    return messages


class _Completions:
    """Adds the reasoning to ``create``. Other attributes come from the wrapped object."""

    def __init__(self, get_inner: Callable[[], Any], memory: ReasoningMemory) -> None:
        self._get_inner = get_inner
        self._memory = memory

    def _prepare(self, kwargs: dict[str, Any]) -> Any:
        """Put the reasoning into the messages of a request. Return the conversation hash."""
        messages = kwargs.get("messages")
        if is_unset(messages) or isinstance(messages, str) or not isinstance(messages, Sequence):
            return None
        kwargs["messages"], state = self._memory._restore(messages)
        return state

    def _finish(self, state: Any, response: Any) -> None:
        if state is None:
            return
        for message in _response_messages(response):
            self._memory._remember(state, message)

    def create(self, **kwargs: Any) -> Any:
        """Call the wrapped ``create`` with the reasoning of the earlier turns."""
        state = self._prepare(kwargs)
        response = self._get_inner().create(**kwargs)
        self._finish(state, response)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_inner(), name)


class _AsyncCompletions(_Completions):
    """Asynchronous version of :class:`_Completions`."""

    async def create(self, **kwargs: Any) -> Any:
        """Call the wrapped ``create`` with the reasoning of the earlier turns."""
        state = self._prepare(kwargs)
        response = await self._get_inner().create(**kwargs)
        self._finish(state, response)
        return response


class _ChatNamespace:
    def __init__(self, completions: _Completions) -> None:
        self.completions = completions


class ReasoningClient:
    """A client with the shape of an OpenAI client that sends the reasoning back.

    The client changes ``chat.completions.create``. Other attributes come from
    the wrapped client.

    To record the requests as the model gets them, put this client around the
    recording client: ``ReasoningClient(recorder.wrap(client))``. Then each
    record has the reasoning in its messages, and
    :func:`camel_tinker.build_conversations` sets ``"reasoning_sent": True`` on
    these turns. ``create_tinker_model`` uses this sequence.

    Args:
        client: The client to wrap, for example a
            :class:`~camel_tinker.native.TinkerChatClient`.
        memory: The memory to use. Give the same memory to the sync client and
            to the async client of one backend. The default is a new memory.
    """

    _completions_cls: type[_Completions] = _Completions

    def __init__(self, client: Any, memory: ReasoningMemory | None = None) -> None:
        self._client = client
        self._memory = memory if memory is not None else ReasoningMemory()
        self.chat = _ChatNamespace(
            self._completions_cls(lambda: client.chat.completions, self._memory)
        )

    @property
    def wrapped(self) -> Any:
        """The client that this object wraps."""
        return self._client

    @property
    def memory(self) -> ReasoningMemory:
        """The memory that has the reasoning of the responses."""
        return self._memory

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class AsyncReasoningClient(ReasoningClient):
    """Asynchronous version of :class:`ReasoningClient`, with the shape of ``AsyncOpenAI``."""

    _completions_cls = _AsyncCompletions
