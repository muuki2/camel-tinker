"""Record each chat-completion request and each response to a JSONL file.

A :class:`TrajectoryRecorder` owns one JSONL file. Wrap a client that has the
shape of an OpenAI client with :meth:`TrajectoryRecorder.wrap`.
:func:`camel_tinker.create_tinker_model` can do this for you. Each call through
the client then adds one line to the file. The line contains these items:

* the run ID, the agent ID, and the time
* the messages and the tool definitions of the request
* the sampling parameters
* the response message, with its tool calls
* the token usage
* for the native transport, the sampled token IDs

Usually, many agents use one model in a run. To identify the calls of each
agent, use one of these two methods:

* Give each agent its own backend with a fixed ``agent_id``.
* Run each agent in a ``with recorder.tag(agent_id=...)`` block.

The tag is a context variable. An asyncio task that starts in the block gets the
tag. A new thread does not get the tag. Thus, set the tag in each thread that
you start. CAMEL starts a thread for ``ChatAgent(step_timeout=...)``, and no tag
gets to this thread. Give these agents a fixed ``agent_id``, and use
:meth:`TrajectoryRecorder.new_run` for the runs. If tags are in use and a call
arrives without a tag, the recorder logs a warning one time.

A lock for each file puts the writes in sequence. Thus, many threads and asyncio
tasks can use one recorder at the same time. They can also use more than one
recorder for the same file. Use a different file for each process.

A recorder only adds lines to the file. A writer that stopped or a write that
failed can leave an incomplete line at the end of the file. The recorder then
starts the next record on a new line. If it did not, the record would join the
incomplete line, and a reader would lose the record.

A record contains the run ID and the agent ID that apply when the call starts.
If the recorder cannot write a record, the call raises that error, although the
model gave a response. An example is a full disk. Thus, a run that cannot record
its calls stops. If the model call fails, the call raises the error of the model
call.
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
"""The version of the JSONL record layout. It increases with each incompatible change."""

logger = logging.getLogger(__name__)

DEFAULT_AGENT_ID = "default"
"""The agent ID of a record if the call has no fixed agent ID and no tag."""

# Request fields never written to disk: they can carry credentials.
_UNRECORDED_FIELDS = frozenset({"extra_headers", "extra_query", "extra_body", "timeout"})

_FILE_LOCKS: dict[str, threading.Lock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = os.path.realpath(path)
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.Lock())


def _ends_mid_line(handle: BinaryIO) -> bool:
    """Return ``True`` if the open file has content that does not end with a newline."""
    try:
        if handle.seek(0, os.SEEK_END) == 0:
            return False
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"
    except OSError:  # not seekable, for example a pipe
        return False


def encode_json_line(value: Any) -> bytes:
    """Return ``value`` as one JSON line in UTF-8.

    UTF-8 cannot contain some text, for example a lone surrogate. The function
    writes this text with JSON escapes. A reader gets the same value from the two
    forms.
    """
    try:
        return (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
    except UnicodeEncodeError:
        return (json.dumps(value, ensure_ascii=True) + "\n").encode("ascii")


def is_unset(value: Any) -> bool:
    """Return ``True`` if ``value`` is the OpenAI marker for an argument without a value."""
    return type(value).__name__ in ("NotGiven", "Omit")


@dataclass(frozen=True)
class _Tags:
    """The run and the agent of a call, as they are when the call starts."""

    run_id: str
    agent_id: str | None
    tagged: bool


def _jsonable(value: Any) -> Any:
    """Change request values and response values into plain JSON types."""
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
    """Get the recorded fields from a ChatCompletion, or from a dict with the same shape.

    The first choice gives ``response``, ``finish_reason``, and ``tinker``. The
    other choices (``n > 1``) go to ``alternatives``. Each of them has the same
    three fields.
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
    """Add chat-completion calls to a JSONL file, with a run ID and an agent ID.

    Args:
        path: The JSONL file. The first write makes the file. The recorder keeps
            the content that the file has.
        run_id: The run ID for calls that are not in a ``tag(run_id=...)`` block.
            The default is a new random ID. To change it, use :meth:`new_run`.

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
        """The run ID that applies here: the innermost ``tag(run_id=...)`` or the default."""
        return self._run_tag.get() or self._run_id

    def new_run(self, run_id: str | None = None) -> str:
        """Start a new default run and return its ID.

        Args:
            run_id: The ID to use. The default is a new random ID.

        Returns:
            The new run ID.
        """
        self._run_id = run_id or uuid.uuid4().hex
        return self._run_id

    @contextlib.contextmanager
    def tag(self, *, agent_id: str | None = None, run_id: str | None = None) -> Iterator[None]:
        """Give an agent ID, a run ID, or the two to the calls in the block.

        You can put a tag block in a tag block. The inner tag has priority. A client
        that has a fixed ``agent_id`` keeps this ID. A tag does not change it.

        Args:
            agent_id: The agent ID for the calls in the block.
            run_id: The run ID for the calls in the block.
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
        """Wrap a client with the shape of an OpenAI client, to record its chat completions.

        Args:
            client: An ``OpenAI`` client, an ``AsyncOpenAI`` client, or a native Tinker
                client.
            agent_id: A fixed agent ID for each call through this client.
            transport: A label that each record keeps, for example ``"native"``.
            asynchronous: ``True`` if ``client`` is asynchronous (the shape of
                ``AsyncOpenAI``).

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
        """Add one record as a JSON line. Each thread can call this method safely.

        The record gets a ``seq`` field. This field is the write counter of this
        recorder. It gives the sequence of the records that the same recorder wrote.

        If the file ends with an incomplete line, the record starts on a new line.
        The incomplete line stays in the file.

        Raises:
            OSError: If the recorder cannot write to the file.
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
    """The data that a recording proxy needs to write a record."""

    def __init__(
        self, recorder: TrajectoryRecorder, agent_id: str | None, transport: str | None
    ) -> None:
        self.recorder = recorder
        self.agent_id = agent_id
        self.transport = transport

    def start(self, method: str, kwargs: Mapping[str, Any]) -> _PendingCall:
        """Keep the time and the tags of a call that starts now."""
        return _PendingCall(self, method, kwargs)


class _PendingCall:
    """A call that is in progress. Its record has the tags that applied when it started."""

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
        """Record the response. If the recorder cannot write the record, raise that error."""
        self._record(response, None)

    def failed(self, error: BaseException) -> None:
        """Record the error. A failed write of the record does not hide ``error``."""
        try:
            self._record(None, error)
        except Exception:
            logger.exception("could not record a failed call; its own error is raised")


def _refuse_stream(kwargs: Mapping[str, Any]) -> None:
    if kwargs.get("stream"):
        raise NotImplementedError("recording streamed responses is not supported; set stream=False")


class _Completions:
    """Records ``create`` and ``parse``. Other attributes come from the wrapped object."""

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
        """The recorder cannot record a stream. This method always raises an error."""
        raise NotImplementedError("recording streamed responses is not supported")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_inner(), name)


class _AsyncCompletions(_Completions):
    """Asynchronous version of :class:`_Completions`."""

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
    """A client with the shape of an OpenAI client that records its chat completions.

    The client records ``chat.completions.create`` and
    ``beta.chat.completions.parse``. Other attributes come from the wrapped client.
    Streaming raises :class:`NotImplementedError`, because the recorder cannot
    record a partial stream.

    Args:
        client: The client to wrap.
        recorder: The recorder that writes the records.
        agent_id: A fixed agent ID for each call through this client.
        transport: A label that each record keeps.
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
        """The client that this object records."""
        return self._client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class AsyncRecordingClient(RecordingClient):
    """Asynchronous version of :class:`RecordingClient`, with the shape of ``AsyncOpenAI``."""

    _completions_cls = _AsyncCompletions
