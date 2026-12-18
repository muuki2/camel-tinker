"""Turn recorded trajectories into training conversations.

:func:`build_conversations` reads the JSONL written by
:class:`~camel_tinker.TrajectoryRecorder` and returns one :class:`Conversation`
per agent per run, with tool calls and tool results kept in place.

An agent's calls within a run normally form one growing conversation: each
request repeats the previous one and adds to it. The conversation is the last
request plus its response. Earlier assistant turns are matched to the recorded
responses that produced them, which restores what CAMEL leaves out when it sends
history back to the model (the model's reasoning) and attaches the sampled token
ids recorded by the native transport. Assistant turns that no recorded response
produced (for example text a caller wrote into an agent's memory) are kept as
context but marked ``"trainable": False``. If an agent's history is reset or
truncated within a run, its calls no longer extend each other; each unbroken
stretch then becomes its own conversation.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .rendering import (
    SAMPLED_KEY,
    TRAINABLE_KEY,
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
"""Edits a conversation's messages before training; receives a deep copy."""

PathLike = str | os.PathLike[str]


@dataclass
class Conversation:
    """One agent's conversation in one run, ready for training.

    Attributes:
        run_id: The run the conversation belongs to.
        agent_id: The agent that held it.
        messages: OpenAI-format messages. Assistant messages may carry
            ``"trainable"`` (``False`` excludes the turn from the loss),
            ``"reasoning_content"`` and ``"tinker_sampled"`` (sampled token ids).
        tools: Tool definitions the agent had, in OpenAI format.
        metadata: Provenance: record ids, transports, models and timestamps.
    """

    run_id: str
    agent_id: str
    messages: list[OpenAIMessage]
    tools: list[OpenAITool] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "run_id": self.run_id,
            "agent_id": self.agent_id,
            "messages": self.messages,
            "tools": self.tools,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Conversation:
        """Build a conversation from :meth:`to_dict` output."""
        return cls(
            run_id=str(data["run_id"]),
            agent_id=str(data["agent_id"]),
            messages=list(data["messages"]),
            tools=list(data["tools"]) if data.get("tools") else None,
            metadata=dict(data.get("metadata") or {}),
        )

    @property
    def num_trainable_turns(self) -> int:
        """Number of assistant turns that will receive loss."""
        return sum(
            1
            for m in self.messages
            if m.get("role") == "assistant" and m.get(TRAINABLE_KEY, True) is not False
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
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
        paths: A JSONL file written by the recorder, or several.

    Returns:
        The records, in file order.

    Raises:
        ValueError: If a line is not a JSON object.
    """
    records: list[dict[str, Any]] = []
    for path in _paths(paths):
        records.extend(_read_jsonl(path))
    return records


def save_conversations(conversations: Iterable[Conversation], path: PathLike) -> None:
    """Write conversations to a JSONL file, one per line, replacing the file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for conversation in conversations:
            handle.write(json.dumps(conversation.to_dict(), ensure_ascii=False) + "\n")


def load_conversations(path: PathLike) -> list[Conversation]:
    """Read conversations written by :func:`save_conversations`."""
    return [Conversation.from_dict(row) for row in _read_jsonl(Path(path))]


def _message_signature(message: Mapping[str, Any]) -> tuple[Any, ...]:
    role = message.get("role")
    if role == "assistant":
        return ("assistant", assistant_signature(message))
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
    return (role, (text or "").strip(), message.get("tool_call_id"))


def _extends(previous: Mapping[str, Any], record: Mapping[str, Any]) -> bool:
    """Whether ``record``'s request continues the conversation of ``previous``."""
    if (previous.get("tools") or None) != (record.get("tools") or None):
        return False
    before, after = previous.get("messages") or [], record.get("messages") or []
    if len(after) < len(before):
        return False
    return all(
        _message_signature(a) == _message_signature(b) for a, b in zip(before, after, strict=False)
    )


def _clean_message(message: Mapping[str, Any]) -> OpenAIMessage:
    """Keep the fields training uses, in OpenAI format."""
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
    message: OpenAIMessage, record: Mapping[str, Any] | None, *, include_truncated: bool
) -> None:
    """Attach what the record knows about how ``message`` was produced."""
    if record is None:
        message[TRAINABLE_KEY] = False
        return
    response = _clean_message(record["response"])
    if response.get("reasoning_content") and not message.get("reasoning_content"):
        message["reasoning_content"] = response["reasoning_content"]
    truncated = record.get("finish_reason") == "length"
    message[TRAINABLE_KEY] = include_truncated or not truncated
    sampled = record.get("tinker") or {}
    token_ids = sampled.get("completion_token_ids")
    if token_ids:
        message[SAMPLED_KEY] = {
            "token_ids": token_ids,
            "base_model": sampled.get("base_model"),
            "renderer": sampled.get("renderer"),
            "signature": assistant_signature(message, include_reasoning=True),
        }


def _episode_to_conversation(
    episode: Sequence[Mapping[str, Any]], *, include_truncated: bool
) -> Conversation:
    last = episode[-1]
    messages = [_clean_message(m) for m in last.get("messages") or []]

    produced: dict[str, deque[Mapping[str, Any]]] = defaultdict(deque)
    for record in episode[:-1]:
        produced[assistant_signature(record["response"])].append(record)
    for message in messages:
        if message["role"] == "assistant":
            queue = produced.get(assistant_signature(message))
            producer = queue.popleft() if queue else None
            _annotate(message, producer, include_truncated=include_truncated)

    if _has_output(last.get("response")):
        final = _clean_message(last["response"])
        _annotate(final, last, include_truncated=include_truncated)
        messages.append(final)

    unused = sum(len(queue) for queue in produced.values())
    if unused:
        logger.debug("%d recorded responses are not part of the final conversation", unused)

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
) -> list[Conversation]:
    """Build one training conversation per agent per run from recorded calls.

    Args:
        source: JSONL path(s) written by the recorder, or already loaded records.
        transform: Called with a deep copy of each conversation's messages; its
            return value replaces them. Use it to edit messages before training,
            for example to remove text from system prompts.
        agent_ids: Keep only these agents.
        run_ids: Keep only these runs.
        include_truncated: Train on responses cut off by the token limit
            (``finish_reason == "length"``). Off by default.

    Returns:
        Conversations ordered by first appearance in the records. Conversations
        without any trainable assistant turn are left out.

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

    agents = set(agent_ids) if agent_ids is not None else None
    runs = set(run_ids) if run_ids is not None else None
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    skipped_errors = 0
    for record in records:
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

    conversations: list[Conversation] = []
    for (run_id, agent_id), group in groups.items():
        ordered = sorted(group, key=lambda r: (str(r.get("timestamp")), int(r.get("seq", 0))))
        episodes: list[list[Mapping[str, Any]]] = [[ordered[0]]]
        for record in ordered[1:]:
            if _extends(episodes[-1][-1], record):
                episodes[-1].append(record)
            else:
                episodes.append([record])
        if len(episodes) > 1:
            logger.warning(
                "agent %r in run %r has %d separate conversations (history reset, "
                "truncated, or tools changed); building one per stretch",
                agent_id,
                run_id,
                len(episodes),
            )
        for episode in episodes:
            conversation = _episode_to_conversation(episode, include_truncated=include_truncated)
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
