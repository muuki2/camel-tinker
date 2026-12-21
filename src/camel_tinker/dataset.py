"""Make training conversations from recorded trajectories.

:func:`build_conversations` reads the JSONL file that
:class:`~camel_tinker.TrajectoryRecorder` wrote. It returns one
:class:`Conversation` for each agent in each run. The tool calls and the tool
results stay in their positions.

Usually, the calls of an agent in a run make one conversation that becomes
longer. Each request contains the previous request and adds to it. The
conversation is the last request and its response.

``build_conversations`` connects each earlier assistant turn to the recorded
response that made it. This restores the reasoning of the model. CAMEL does not
include the reasoning when it sends the history to the model. The function also
attaches the sampled token IDs that the native transport recorded.

These rules apply:

* Some assistant turns did not come from a recorded response. An example is text
  that a caller wrote into the memory of an agent. These turns stay as context,
  with ``"trainable": False``.
* Truncated outputs and outputs that the native transport could not parse also
  get ``"trainable": False``. The arguments of ``build_conversations`` can
  change this.
* In a run, a program can reset the history of an agent, cut it, or change its
  sequence. Then the calls do not continue one another. Each continuous part
  becomes one conversation.
* A call with ``n > 1`` choices adds no last turn, because CAMEL lets the caller
  select one choice.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .recorder import RECORD_SCHEMA_VERSION, encode_json_line
from .rendering import (
    REASONING_SENT_KEY,
    SAMPLED_KEY,
    TRAINABLE_KEY,
    ConversionError,
    OpenAIMessage,
    OpenAITool,
    assistant_signature,
    split_reasoning,
)

__all__ = [
    "Conversation",
    "MessageTransform",
    "build_conversations",
    "load_conversations",
    "load_records",
    "save_conversations",
]

logger = logging.getLogger(__name__)

MessageTransform = Callable[[list[OpenAIMessage]], list[OpenAIMessage]]
"""A function that changes the messages of a conversation before training. It gets a deep copy."""

PathLike = str | os.PathLike[str]


@dataclass
class Conversation:
    """The conversation of one agent in one run, prepared for training.

    Attributes:
        run_id: The run of the conversation.
        agent_id: The agent of the conversation.
        messages: Messages in the OpenAI format. An assistant message can have
            these keys:

            * ``"trainable"``: ``False`` removes the turn from the loss.
            * ``"reasoning_content"``: the reasoning of the turn.
            * ``"reasoning_sent"``: ``True`` if later requests sent the
              reasoning back to the model.
            * ``"tinker_sampled"``: the sampled token IDs.
        tools: The tool definitions of the agent, in the OpenAI format.
        metadata: The source of the conversation: record IDs, transports, models,
            and times.
    """

    run_id: str
    agent_id: str
    messages: list[OpenAIMessage]
    tools: list[OpenAITool] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "messages": self.messages,
            "tools": self.tools,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Conversation:
        """Make a conversation from the output of :meth:`to_dict`."""
        return cls(
            run_id=str(data["run_id"]),
            agent_id=str(data["agent_id"]),
            messages=list(data["messages"]),
            tools=list(data["tools"]) if data.get("tools") else None,
            metadata=dict(data.get("metadata") or {}),
        )

    @property
    def num_trainable_turns(self) -> int:
        """The number of assistant turns that get loss."""
        return sum(
            1
            for m in self.messages
            if m.get("role") == "assistant" and m.get(TRAINABLE_KEY, True) is not False
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSON objects, one from each line.

    A writer that stopped can leave an incomplete last line. The function ignores
    this line and logs a warning. Invalid JSON at a different position is an error.
    """
    rows: list[dict[str, Any]] = []
    # utf-8-sig also reads a file that an editor saved with a byte order mark.
    with path.open(encoding="utf-8-sig") as handle:
        lines = handle.readlines()
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    for index, line in enumerate(lines):
        number = index + 1
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == last:
                logger.warning("%s:%d: skipped an incomplete last line (%s)", path, number, exc)
                continue
            raise ValueError(
                f"{path}:{number}: invalid JSON: {exc}. If an interrupted write left "
                "this line, remove it"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        rows.append(row)
    return rows


def _paths(paths: PathLike | Iterable[PathLike]) -> list[Path]:
    if isinstance(paths, str | os.PathLike):
        return [Path(paths)]
    return [Path(p) for p in paths]


def load_records(paths: PathLike | Iterable[PathLike]) -> list[dict[str, Any]]:
    """Read trajectory records from one or more JSONL files.

    Args:
        paths: One JSONL file that the recorder wrote, or more than one.

    Returns:
        The records, in the sequence of the files.

    Raises:
        ValueError: If a line that is not the last line is not a JSON object.
    """
    records: list[dict[str, Any]] = []
    for path in _paths(paths):
        records.extend(_read_jsonl(path))
    return records


def save_conversations(conversations: Iterable[Conversation], path: PathLike) -> None:
    """Write conversations to a JSONL file, one on each line. This replaces the file.

    The function replaces the file only after it wrote each conversation. If an
    error occurs, a file that is at ``path`` stays as it was.
    """
    target = Path(os.path.realpath(path))
    lines = [encode_json_line(conversation.to_dict()) for conversation in conversations]
    target.parent.mkdir(parents=True, exist_ok=True)
    # Same directory, so that os.replace is one atomic step.
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(b"".join(lines))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load_conversations(path: PathLike) -> list[Conversation]:
    """Read conversations that :func:`save_conversations` wrote."""
    return [Conversation.from_dict(row) for row in _read_jsonl(Path(path))]


def _assistant_key(message: Mapping[str, Any]) -> str:
    """:func:`assistant_signature`, or a plain dump of content that it cannot read.

    Training cannot use a turn that has a content part that is not text (an image,
    a refusal). But such a turn must not stop the work on the other conversations.
    """
    try:
        return assistant_signature(message)
    except ConversionError:
        parts = [message.get("content"), message.get("tool_calls")]
        return "raw:" + json.dumps(parts, sort_keys=True, default=str)


def _message_signature(message: Mapping[str, Any]) -> tuple[Any, ...]:
    role = message.get("role")
    if role == "assistant":
        return ("assistant", _assistant_key(message))
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
    return (role, (text or "").strip(), message.get("tool_call_id"))


@dataclass(frozen=True)
class _Output:
    """One model output of a recorded call: a choice with its sampling data."""

    message: Mapping[str, Any]
    finish_reason: str | None
    tinker: Mapping[str, Any] | None


def _outputs(record: Mapping[str, Any]) -> list[_Output]:
    """All choices of a recorded call. There is more than one only for ``n > 1``."""
    choices = [record, *(record.get("alternatives") or [])]
    return [
        _Output(c["response"], c.get("finish_reason"), c.get("tinker"))
        for c in choices
        if c.get("response")
    ]


def _extends(previous: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Return ``True`` if the request of ``record`` continues the conversation of ``previous``.

    The request must contain the previous request and add to it. If the first added
    message is an assistant message, it must be an output of the previous call. An
    identical request is a new sample. It does not continue the conversation.
    """
    if (previous.get("tools") or None) != (record.get("tools") or None):
        return False
    before, after = previous.get("messages") or [], record.get("messages") or []
    if len(after) <= len(before):
        return False
    prefix = after[: len(before)]
    if not all(
        _message_signature(a) == _message_signature(b) for a, b in zip(before, prefix, strict=True)
    ):
        return False
    following = after[len(before)]
    if following.get("role") == "assistant":
        produced = {
            _message_signature(o.message) for o in _outputs(previous) if _has_output(o.message)
        }
        if produced and _message_signature(following) not in produced:
            return False
    return True


def _is_malformed(output: _Output) -> bool:
    """Return ``True`` if the native transport got a malformed output (not a truncated one)."""
    sampled = output.tinker
    if not sampled:
        return False
    if sampled.get("unparsed_tool_calls"):
        return True
    termination = sampled.get("termination")
    return termination not in ("stop_sequence", "eos") and output.finish_reason != "length"


def _clean_message(message: Mapping[str, Any]) -> OpenAIMessage:
    """Keep the fields that training uses, in the OpenAI format. The result is a full copy."""
    message = copy.deepcopy(dict(message))
    role = message.get("role")
    cleaned: OpenAIMessage = {"role": role, "content": message.get("content") or ""}
    if role == "assistant":
        reasoning, text = (
            split_reasoning(cleaned["content"])
            if isinstance(cleaned["content"], str)
            else (None, cleaned["content"])
        )
        cleaned["content"] = text
        reasoning = message.get("reasoning_content") or message.get("reasoning") or reasoning
        if reasoning:
            cleaned["reasoning_content"] = reasoning
        calls = [
            {
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": (call.get("function") or {}).get("name"),
                    "arguments": (call.get("function") or {}).get("arguments", "{}"),
                },
            }
            for call in message.get("tool_calls") or []
        ]
        if calls:
            cleaned["tool_calls"] = calls
    for key in ("tool_call_id", "name"):
        if key in message and role != "assistant":
            cleaned[key] = message[key]
    return cleaned


def _has_output(message: Mapping[str, Any] | None) -> bool:
    if not message:
        return False
    content = message.get("content")
    return bool(message.get("tool_calls")) or bool(isinstance(content, str) and content.strip())


def _annotate(
    message: OpenAIMessage,
    output: _Output | None,
    *,
    include_truncated: bool,
    include_malformed: bool,
) -> None:
    """Attach the data of the record about how the model made ``message``."""
    if output is None:
        message[TRAINABLE_KEY] = False
        return
    response = _clean_message(output.message)
    if response.get("reasoning_content") and not message.get("reasoning_content"):
        message["reasoning_content"] = response["reasoning_content"]
    truncated = output.finish_reason == "length"
    malformed = _is_malformed(output)
    message[TRAINABLE_KEY] = (include_truncated or not truncated) and (
        include_malformed or not malformed
    )
    sampled = output.tinker or {}
    token_ids = sampled.get("completion_token_ids")
    if token_ids:
        message[SAMPLED_KEY] = {
            "token_ids": token_ids,
            "base_model": sampled.get("base_model"),
            "renderer": sampled.get("renderer"),
            "signature": assistant_signature(message, include_reasoning=True),
        }
        if sampled.get("prompt_sha256"):
            message[SAMPLED_KEY]["prompt_sha256"] = sampled["prompt_sha256"]


def _order(record: Mapping[str, Any]) -> tuple[str, int]:
    """Sort key: the start time of the call, then the write counter of the recorder."""
    seq = record.get("seq")
    return (str(record.get("timestamp") or ""), seq if isinstance(seq, int) else 0)


def _episode_to_conversation(
    episode: Sequence[Mapping[str, Any]], *, include_truncated: bool, include_malformed: bool
) -> Conversation:
    last = episode[-1]
    messages = [_clean_message(m) for m in last.get("messages") or []]
    flags = {"include_truncated": include_truncated, "include_malformed": include_malformed}

    produced: dict[str, deque[_Output]] = defaultdict(deque)
    for record in episode[:-1]:
        for output in _outputs(record):
            produced[_assistant_key(output.message)].append(output)
    for message in messages:
        if message["role"] == "assistant":
            if message.get("reasoning_content"):
                # The request carried the reasoning, so the model saw it as history.
                message[REASONING_SENT_KEY] = True
            queue = produced.get(_assistant_key(message))
            _annotate(message, queue.popleft() if queue else None, **flags)

    if int(last.get("num_choices") or 1) > 1:
        # CAMEL adds no choice of an n > 1 call to the history; the caller picks one.
        # The pick is unknown here, so no final turn is guessed.
        logger.info(
            "run %r agent %r: the last call returned %d choices; no final turn is added",
            last.get("run_id"),
            last.get("agent_id"),
            last.get("num_choices"),
        )
    elif _has_output(last.get("response")):
        final = _clean_message(last["response"])
        _annotate(final, _outputs(last)[0], **flags)
        messages.append(final)

    unused = sum(len(queue) for queue in produced.values())
    if unused:
        logger.info("%d recorded outputs are not part of the final conversation", unused)

    return Conversation(
        run_id=str(last["run_id"]),
        agent_id=str(last["agent_id"]),
        messages=messages,
        tools=copy.deepcopy(last.get("tools")) or None,
        metadata={
            "record_ids": [r.get("record_id") for r in episode],
            "transports": sorted({str(r.get("transport")) for r in episode}),
            "models": sorted({str(r.get("model")) for r in episode}),
            "first_timestamp": episode[0].get("timestamp"),
            "last_timestamp": last.get("timestamp"),
        },
    )


def build_conversations(
    source: PathLike | Iterable[PathLike] | Sequence[Mapping[str, Any]],
    *,
    transform: MessageTransform | None = None,
    agent_ids: Iterable[str] | None = None,
    run_ids: Iterable[str] | None = None,
    include_truncated: bool = False,
    include_malformed: bool = False,
) -> list[Conversation]:
    """Make one training conversation for each agent in each run from recorded calls.

    Args:
        source: One or more JSONL paths that the recorder wrote, or a list of
            loaded records. A record that occurs more than one time (the same
            ``record_id``) counts one time.
        transform: A function that gets a deep copy of the messages of each
            conversation. Its return value replaces the messages. Use it to change
            messages before training, for example to remove text from system
            prompts.
        agent_ids: Keep only these agents. One string is one agent ID.
        run_ids: Keep only these runs. One string is one run ID.
        include_truncated: Train on responses that the token limit stopped
            (``finish_reason == "length"``). The default is off.
        include_malformed: Train on outputs that the native transport could not
            parse fully, for example tool calls with invalid JSON. The default is
            off.

    Returns:
        The conversations, in the sequence in which they first occur in the
        records. A conversation that has no trainable assistant turn is not in the
        result.

    Raises:
        ValueError: If a line that is not the last line of a file is not a JSON
            object. Also if a record has a newer layout than this version can
            read.
        TypeError: If ``transform`` does not return a list of message dicts.

    Example:
        >>> def strip_hint(messages):
        ...     for m in messages:
        ...         if m["role"] == "system":
        ...             m["content"] = m["content"].replace(HINT, "")
        ...     return messages
        >>> conversations = build_conversations("runs/t.jsonl", transform=strip_hint)
    """
    if isinstance(source, str | os.PathLike):
        records: list[Mapping[str, Any]] = list(load_records(source))
    else:
        items = list(source)
        if items and isinstance(items[0], Mapping):
            records = [r for r in items if isinstance(r, Mapping)]
        else:
            records = list(load_records(items))  # type: ignore[arg-type]

    if isinstance(agent_ids, str):
        agent_ids = [agent_ids]
    if isinstance(run_ids, str):
        run_ids = [run_ids]
    agents = set(agent_ids) if agent_ids is not None else None
    runs = set(run_ids) if run_ids is not None else None
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    skipped_errors = duplicates = 0
    seen: set[str] = set()
    for record in records:
        version = record.get("schema_version")
        if isinstance(version, int) and version > RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"a record has schema_version {version}, but this version of camel-tinker "
                f"reads schema_version {RECORD_SCHEMA_VERSION} or lower; upgrade camel-tinker"
            )
        record_id = record.get("record_id")
        if isinstance(record_id, str):
            if record_id in seen:
                duplicates += 1
                continue
            seen.add(record_id)
        if record.get("error") is not None or not record.get("response"):
            skipped_errors += 1
            continue
        key = (str(record.get("run_id")), str(record.get("agent_id")))
        if (agents is not None and key[1] not in agents) or (
            runs is not None and key[0] not in runs
        ):
            continue
        groups[key].append(record)
    if skipped_errors:
        logger.info("skipped %d failed calls", skipped_errors)
    if duplicates:
        logger.info("skipped %d duplicate records", duplicates)

    conversations: list[Conversation] = []
    for (run_id, agent_id), group in groups.items():
        ordered = sorted(group, key=_order)
        episodes: list[list[Mapping[str, Any]]] = [[ordered[0]]]
        for record in ordered[1:]:
            if _extends(episodes[-1][-1], record):
                episodes[-1].append(record)
            else:
                episodes.append([record])
        if len(episodes) > 1:
            logger.warning(
                "agent %r in run %r has %d separate conversations (history reset, "
                "truncated or reordered, or tools changed); building one per stretch",
                agent_id,
                run_id,
                len(episodes),
            )
        for episode in episodes:
            conversation = _episode_to_conversation(
                episode, include_truncated=include_truncated, include_malformed=include_malformed
            )
            if transform is not None:
                edited = transform(copy.deepcopy(conversation.messages))
                if not isinstance(edited, list) or not all(isinstance(m, dict) for m in edited):
                    raise TypeError("transform must return a list of message dicts")
                conversation.messages = edited
            if conversation.num_trainable_turns == 0:
                logger.info("run %r agent %r has no trainable turn; skipped", run_id, agent_id)
                continue
            conversations.append(conversation)
    return conversations
