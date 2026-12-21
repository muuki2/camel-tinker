"""Record every chat-completion request and response to a JSONL file.

A :class:`TrajectoryRecorder` owns one JSONL file. Wrap an OpenAI-shaped client
with :meth:`TrajectoryRecorder.wrap` (or let
:func:`camel_tinker.create_tinker_model` do it) and every call through the client
appends one line: run id, agent id, timestamp, the messages and tool definitions
sent, the sampling parameters, the response message with its tool calls, token
usage, and for the native transport the sampled token ids.

Several agents usually share one model in a run. Tell their calls apart either by
giving each agent its own backend with a fixed ``agent_id``, or by running each
agent inside ``with recorder.tag(agent_id=...)``. The tag is a context variable:
it follows asyncio tasks created inside the block, but a new thread starts without
it. Set the tag inside threads you start. CAMEL itself starts a thread for
``ChatAgent(step_timeout=...)``, which no tag reaches: give such agents a fixed
``agent_id`` and mark runs with :meth:`TrajectoryRecorder.new_run`. The recorder
logs a warning the first time an untagged call arrives while tags are in use.

Writes are serialized by a lock per file, so one recorder (or several pointing at
the same file) can be used from many threads and asyncio tasks at once. Separate
processes should write separate files.

A recorder only appends. If the file ends with an incomplete line, as a killed
writer or a failed write leaves it, the recorder starts the next record on a new
line, so the record does not join the incomplete line and get lost with it.

A record holds the run id and the agent id that were in effect when the call
started. If a record cannot be written, for example because the disk is full, the
call raises that error although the model has answered: a run that cannot record
its calls stops. If the model call itself failed, its own error is raised.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import itertools
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from pydantic import BaseModel

__all__ = [
    "DEFAULT_AGENT_ID",
    "RECORD_SCHEMA_VERSION",
    "AsyncRecordingClient",
    "RecordingClient",
    "TrajectoryRecorder",
]

RECORD_SCHEMA_VERSION = 1
"""Version of the JSONL record layout; bumped on incompatible changes."""

logger = logging.getLogger(__name__)

DEFAULT_AGENT_ID = "default"
"""Agent id recorded when a call has neither a fixed agent id nor a tag."""

# Request fields never written to disk: they can carry credentials.
_UNRECORDED_FIELDS = frozenset({"extra_headers", "extra_query", "extra_body", "timeout"})

_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = os.path.realpath(path)
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.Lock())


def _ends_mid_line(handle: BinaryIO) -> bool:
    """Whether the open file has content that does not end with a newline."""
    try:
        if handle.seek(0, os.SEEK_END) == 0:
            return False
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"
    except OSError:  # not seekable, for example a pipe
        return False


def encode_json_line(value: Any) -> bytes:
    """Return ``value`` as one JSON line in UTF-8.

    Text that UTF-8 cannot hold (a lone surrogate) is written with JSON escapes
    instead. Both forms read back to the same value.
    """
    try:
        return (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
    except UnicodeEncodeError:
        return (json.dumps(value, ensure_ascii=True) + "\n").encode("ascii")


def is_unset(value: Any) -> bool:
    """Whether ``value`` is the OpenAI client's marker for an argument not given."""
    return type(value).__name__ in ("NotGiven", "Omit")


@dataclass(frozen=True)
class _Tags:
    """The run and agent a call belongs to, read when the call starts."""

    run_id: str
    agent_id: str | None
    tagged: bool


def _jsonable(value: Any) -> Any:
    """Convert request and response values to plain JSON types."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump(mode="json", exclude_none=True))
    if isinstance(value, type) and issubclass(value, BaseModel):
        return {"pydantic_model": value.__qualname__, "schema": value.model_json_schema()}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(v) for v in value]
    return str(value)


def _choice_fields(
    choice: Mapping[str, Any], extra: Mapping[str, Any] | None, index: int
) -> dict[str, Any]:
    """The recorded fields of one choice: message, finish reason, sampled tokens."""
    fields: dict[str, Any] = {
        "response": choice.get("message"),
        "finish_reason": choice.get("finish_reason"),
        "tinker": None,
    }
    if extra is not None:
        sampled_choices = extra.get("choices") or []
        sampled = sampled_choices[index] if index < len(sampled_choices) else {}
        fields["tinker"] = {
            "base_model": extra.get("base_model"),
            "renderer": extra.get("renderer"),
            "prompt_token_count": extra.get("prompt_token_count"),
            "prompt_sha256": extra.get("prompt_sha256"),
            "completion_token_ids": sampled.get("token_ids"),
            "termination": sampled.get("termination"),
            "unparsed_tool_calls": sampled.get("unparsed_tool_calls", 0),
        }
    return fields


def _response_fields(response: Any) -> dict[str, Any]:
    """Extract the recorded fields from a ChatCompletion (or a dict shaped like one).

    The first choice fills ``response``, ``finish_reason`` and ``tinker``. Further
    choices (``n > 1``) go to ``alternatives``, each with the same three fields.
    """
    dump = _jsonable(response)
    if not isinstance(dump, dict):
        return {
            "response": None,
            "finish_reason": None,
            "usage": None,
            "num_choices": 0,
            "tinker": None,
            "alternatives": None,
        }
    choices = [c for c in dump.get("choices") or [] if isinstance(c, dict)]
    extra = dump.get("tinker") if isinstance(dump.get("tinker"), dict) else None
    fields = _choice_fields(choices[0] if choices else {}, extra, 0)
    fields["usage"] = dump.get("usage")
    fields["num_choices"] = len(choices)
    fields["alternatives"] = (
        [_choice_fields(choice, extra, i) for i, choice in enumerate(choices) if i > 0]
        if len(choices) > 1
        else None
    )
    return fields


class TrajectoryRecorder:
    """Append chat-completion calls to a JSONL file, tagged by run and agent.

    Args:
        path: The JSONL file. Created on first write; existing content is kept.
        run_id: Run id for calls made outside any ``tag(run_id=...)`` block.
            Defaults to a fresh random id. Change it with :meth:`new_run`.

    Example:
        >>> recorder = TrajectoryRecorder("runs/trajectories.jsonl")
        >>> model = create_tinker_model("Qwen/Qwen3.5-4B", recorder=recorder)
        >>> with recorder.tag(agent_id="solver"):
        ...     ChatAgent(model=model).step("Hi")
    """

    def __init__(self, path: str | os.PathLike[str], *, run_id: str | None = None) -> None:
        self.path = Path(path)
        self._run_id = run_id or uuid.uuid4().hex
        self._agent_tag: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            f"camel_tinker_agent_{id(self)}", default=None
        )
        self._run_tag: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            f"camel_tinker_run_{id(self)}", default=None
        )
        self._seq = itertools.count()
        self._lock = _lock_for(self.path)
        self._tags_used = False
        self._warned_untagged = False

    @property
    def run_id(self) -> str:
        """The run id in effect here: the innermost ``tag(run_id=...)``, else the default."""
        return self._run_tag.get() or self._run_id

    def new_run(self, run_id: str | None = None) -> str:
        """Start a new default run and return its id.

        Args:
            run_id: The id to use. Defaults to a fresh random id.

        Returns:
            The new run id.
        """
        self._run_id = run_id or uuid.uuid4().hex
        return self._run_id

    @contextlib.contextmanager
    def tag(self, *, agent_id: str | None = None, run_id: str | None = None) -> Iterator[None]:
        """Tag calls made inside the block with an agent id and/or a run id.

        Tags nest; an inner tag overrides an outer one. A client wrapped with a
        fixed ``agent_id`` keeps it regardless of tags.

        Args:
            agent_id: Agent id for calls in the block.
            run_id: Run id for calls in the block.
        """
        self._tags_used = True
        agent_token = self._agent_tag.set(agent_id) if agent_id is not None else None
        run_token = self._run_tag.set(run_id) if run_id is not None else None
        try:
            yield
        finally:
            if run_token is not None:
                self._run_tag.reset(run_token)
            if agent_token is not None:
                self._agent_tag.reset(agent_token)

    def wrap(
        self,
        client: Any,
        *,
        agent_id: str | None = None,
        transport: str | None = None,
        asynchronous: bool = False,
    ) -> RecordingClient | AsyncRecordingClient:
        """Wrap an OpenAI-shaped client so its chat completions are recorded.

        Args:
            client: An ``OpenAI``/``AsyncOpenAI`` client or a native Tinker client.
            agent_id: Fixed agent id for every call through this client.
            transport: Label stored with each record, for example ``"native"``.
            asynchronous: ``True`` if ``client`` is async (``AsyncOpenAI``-shaped).

        Returns:
            A client with the same ``chat.completions`` interface.
        """
        cls = AsyncRecordingClient if asynchronous else RecordingClient
        return cls(client, self, agent_id=agent_id, transport=transport)

    def _current_tags(self) -> _Tags:
        agent_id, run_id = self._agent_tag.get(), self._run_tag.get()
        return _Tags(
            run_id=run_id or self._run_id,
            agent_id=agent_id,
            tagged=agent_id is not None or run_id is not None,
        )

    def write(self, entry: Mapping[str, Any]) -> None:
        """Append one record as a JSON line. Safe to call from any thread.

        The record gets a ``seq`` field: this recorder's write counter, which
        orders records written by the same recorder.

        If the file ends with an incomplete line, the record starts on a new
        line. The incomplete line stays in the file.

        Raises:
            OSError: If the file cannot be written.
        """
        record = _jsonable(entry)
        with self._lock:
            record["seq"] = next(self._seq)
            data = encode_json_line(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as handle:
                if _ends_mid_line(handle):
                    logger.warning(
                        "%s ends with an incomplete line, as an interrupted write leaves "
                        "it. New records start on a new line. Remove the incomplete line "
                        "before you read the file.",
                        self.path,
                    )
                    data = b"\n" + data
                handle.write(data)

    def _record_call(
        self,
        *,
        kwargs: Mapping[str, Any],
        response: Any,
        error: BaseException | None,
        started: float,
        latency_s: float,
        agent_id: str | None,
        transport: str | None,
        method: str,
        tags: _Tags,
    ) -> None:
        params = {
            key: value
            for key, value in kwargs.items()
            if key not in ("messages", "tools")
            and key not in _UNRECORDED_FIELDS
            and not is_unset(value)
        }
        if self._tags_used and agent_id is None and not tags.tagged and not self._warned_untagged:
            self._warned_untagged = True
            logger.warning(
                "a call reached the recorder without a tag although tags are in use. "
                "Tags do not reach threads that start without the caller's context, "
                "for example the thread of ChatAgent(step_timeout=...). For these agents, "
                "give the backend a fixed agent_id and use recorder.new_run()."
            )
        entry: dict[str, Any] = {
            "schema_version": RECORD_SCHEMA_VERSION,
            "record_id": uuid.uuid4().hex,
            "run_id": tags.run_id,
            "agent_id": agent_id or tags.agent_id or DEFAULT_AGENT_ID,
            "timestamp": datetime.fromtimestamp(started, tz=UTC).isoformat(),
            "transport": transport,
            "method": method,
            "model": kwargs.get("model"),
            "messages": kwargs.get("messages", []),
            "tools": kwargs.get("tools") or None,
            "params": params,
            "latency_s": round(latency_s, 6),
            "error": None,
        }
        if error is None:
            entry.update(_response_fields(response))
        else:
            entry.update(_response_fields(None))
            entry["error"] = {"type": type(error).__name__, "message": str(error)}
        self.write(entry)


class _CallContext:
    """What a recording proxy needs to write a record."""

    def __init__(
        self, recorder: TrajectoryRecorder, agent_id: str | None, transport: str | None
    ) -> None:
        self.recorder = recorder
        self.agent_id = agent_id
        self.transport = transport

    def start(self, method: str, kwargs: Mapping[str, Any]) -> _PendingCall:
        """Note the time and the tags of a call that is about to be made."""
        return _PendingCall(self, method, kwargs)


class _PendingCall:
    """A call in flight. Its record holds the tags in effect when it started."""

    def __init__(self, ctx: _CallContext, method: str, kwargs: Mapping[str, Any]) -> None:
        self._ctx = ctx
        self._method = method
        self._kwargs = kwargs
        self._started, self._t0 = time.time(), time.perf_counter()
        self._tags = ctx.recorder._current_tags()

    def _record(self, response: Any, error: BaseException | None) -> None:
        self._ctx.recorder._record_call(
            kwargs=self._kwargs,
            response=response,
            error=error,
            started=self._started,
            latency_s=time.perf_counter() - self._t0,
            agent_id=self._ctx.agent_id,
            transport=self._ctx.transport,
            method=self._method,
            tags=self._tags,
        )

    def succeeded(self, response: Any) -> None:
        """Record the response. A failure to write the record is raised."""
        self._record(response, None)

    def failed(self, error: BaseException) -> None:
        """Record the error. A failure to write the record never hides ``error``."""
        try:
            self._record(None, error)
        except Exception:
            logger.exception("could not record a failed call; its own error is raised")


def _refuse_stream(kwargs: Mapping[str, Any]) -> None:
    if kwargs.get("stream"):
        raise NotImplementedError("recording streamed responses is not supported; set stream=False")


class _Completions:
    """Records ``create`` and ``parse``; passes anything else through."""

    def __init__(self, get_inner: Callable[[], Any], ctx: _CallContext, prefix: str) -> None:
        self._get_inner = get_inner
        self._ctx = ctx
        self._prefix = prefix

    def _call(self, method: str, kwargs: dict[str, Any]) -> Any:
        _refuse_stream(kwargs)
        call = self._ctx.start(f"{self._prefix}.{method}", kwargs)
        try:
            response = getattr(self._get_inner(), method)(**kwargs)
        except Exception as exc:
            call.failed(exc)
            raise
        if inspect.isawaitable(response):
            # Nothing ran yet: an async client only starts when it is awaited.
            close = getattr(response, "close", None)
            if callable(close):
                close()
            raise TypeError(
                "the wrapped client is asynchronous; wrap it with "
                "recorder.wrap(client, asynchronous=True)"
            )
        call.succeeded(response)
        return response

    def create(self, **kwargs: Any) -> Any:
        """Call the wrapped ``create`` and record the call."""
        return self._call("create", kwargs)

    def parse(self, **kwargs: Any) -> Any:
        """Call the wrapped ``parse`` (structured output) and record the call."""
        return self._call("parse", kwargs)

    def stream(self, **kwargs: Any) -> Any:
        """Streaming cannot be recorded; always raises."""
        raise NotImplementedError("recording streamed responses is not supported")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_inner(), name)


class _AsyncCompletions(_Completions):
    """Async counterpart of :class:`_Completions`."""

    _warned_sync = False

    async def _acall(self, method: str, kwargs: dict[str, Any]) -> Any:
        _refuse_stream(kwargs)
        call = self._ctx.start(f"{self._prefix}.{method}", kwargs)
        try:
            response = getattr(self._get_inner(), method)(**kwargs)
            if inspect.isawaitable(response):
                response = await response
            elif not self._warned_sync:
                # The call already ran (and blocked the event loop). Keep its response.
                self._warned_sync = True
                logger.warning(
                    "the wrapped client is synchronous but was wrapped with "
                    "asynchronous=True; its calls block the event loop"
                )
        except Exception as exc:
            call.failed(exc)
            raise
        call.succeeded(response)
        return response

    async def create(self, **kwargs: Any) -> Any:
        """Call the wrapped ``create`` and record the call."""
        return await self._acall("create", kwargs)

    async def parse(self, **kwargs: Any) -> Any:
        """Call the wrapped ``parse`` (structured output) and record the call."""
        return await self._acall("parse", kwargs)


class _ChatNamespace:
    def __init__(self, completions: _Completions) -> None:
        self.completions = completions


class _BetaNamespace:
    def __init__(self, chat: _ChatNamespace) -> None:
        self.chat = chat


class RecordingClient:
    """An OpenAI-shaped client that records its chat completions.

    ``chat.completions.create`` and ``beta.chat.completions.parse`` are recorded;
    other attributes pass through to the wrapped client. Streaming raises
    :class:`NotImplementedError` because a partial stream cannot be recorded.

    Args:
        client: The client to wrap.
        recorder: Where to write records.
        agent_id: Fixed agent id for every call through this client.
        transport: Label stored with each record.
    """

    _completions_cls: type[_Completions] = _Completions

    def __init__(
        self,
        client: Any,
        recorder: TrajectoryRecorder,
        *,
        agent_id: str | None = None,
        transport: str | None = None,
    ) -> None:
        self._client = client
        ctx = _CallContext(recorder, agent_id, transport)
        cls = self._completions_cls
        self.chat = _ChatNamespace(cls(lambda: client.chat.completions, ctx, "chat.completions"))
        self.beta = _BetaNamespace(
            _ChatNamespace(cls(lambda: client.beta.chat.completions, ctx, "beta.chat.completions"))
        )

    @property
    def wrapped(self) -> Any:
        """The client being recorded."""
        return self._client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class AsyncRecordingClient(RecordingClient):
    """Async counterpart of :class:`RecordingClient` (``AsyncOpenAI``-shaped)."""

    _completions_cls = _AsyncCompletions
