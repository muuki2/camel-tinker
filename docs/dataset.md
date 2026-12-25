# Make a dataset

This page is a part of the [camel-tinker documentation](README.md).

`build_conversations` makes training conversations from the records.

```python
HINT = " Use the add tool for each sum."  # Text to remove from the system prompt.


def strip_hint(messages):
    for m in messages:
        if m["role"] == "system":
            m["content"] = m["content"].replace(HINT, "")
    return messages


conversations = build_conversations("runs/t.jsonl", transform=strip_hint)
```

`build_conversations` operates as follows:

- It makes one conversation for each agent in each run. It keeps the tool calls
  and the tool results.
- A request continues a conversation only if it contains the previous request
  and adds to it. The first added assistant message must be an output of the
  previous request.
- The history of an agent can be reset or cut in a run. The tools of an agent
  can also change. In these cases, `build_conversations` makes one conversation
  for each continuous part, and it logs a warning.
- camel-ai 0.2.90 changes the order of the history after a step that has two or
  more tool rounds. In the next step, the final answer comes before the second
  tool round. `build_conversations` then starts a new conversation at that
  step, and it logs the same warning. The training data stays the same as the
  data that the model saw. camel-ai has a report for this problem:
  <https://github.com/camel-ai/camel/issues/4340>.
- Two identical requests are two different samples. For example, if you ask a
  new agent the same question three times, you get three conversations.
- Give each conversation its own run ID or agent ID. If conversations with the
  same two IDs occur at the same time, `build_conversations` cannot connect
  their calls. It then makes one conversation for each call.
- To use only some agents or some runs, set `agent_ids=` or `run_ids=`.
- CAMEL does not send the reasoning of an assistant back to the model.
  `build_conversations` gets the reasoning from the recorded responses. It also
  attaches the sampled token IDs.
- If the requests do have the reasoning, `build_conversations` sets
  `"reasoning_sent": True` on that turn. Training then keeps the reasoning in
  the history, as the model saw it. `create_tinker_model(...,
  send_reasoning=True)` sends the reasoning back. See
  [Transports](transports.md#reasoning-in-the-history).
- Some assistant turns do not come from a recorded response, for example text
  that a program wrote into the memory of an agent. `build_conversations` keeps
  these turns as context and sets `"trainable": False` on them.
- If a response stopped at `max_tokens`, `build_conversations` sets
  `"trainable": False` on it. To train on these responses, use
  `build_conversations(..., include_truncated=True)`.
- If the native transport could not parse a response, `build_conversations`
  also sets `"trainable": False` on it. An example is a tool call with invalid
  JSON. To train on these responses, use
  `build_conversations(..., include_malformed=True)`.
- For a request with `n > 1`, CAMEL puts no choice into the history. Your
  program selects one choice. `build_conversations` finds the selected choice in
  the next request and trains on it. If no request follows, it adds no turn.
- `transform` gets a deep copy of the messages of each conversation. It must
  return the messages for training.
- If `transform` changes a turn that has sampled token IDs, the trainer renders
  that turn again from text. The trainer also logs a warning.
- If the same record occurs more than one time, for example in two files,
  `build_conversations` uses it one time.
- If the last line of a file is incomplete, `build_conversations` ignores it
  and logs a warning. This occurs if a process stops during a write. An invalid
  line at a different position causes an error.
- If a recorder continues a file after an incomplete line, that line is no
  longer the last line. It then causes an error that gives the line number.
  Remove that line. All complete records stay in the file.
- `save_conversations` writes conversations to a JSONL file. It replaces the
  file only after it wrote all conversations. `load_conversations` reads them.
- `load_records` reads the records of one or more files.
