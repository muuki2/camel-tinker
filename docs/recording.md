# Record trajectories

This page is a part of the [camel-tinker documentation](README.md).

`TrajectoryRecorder` writes each model call to a JSONL file.

```python
recorder = TrajectoryRecorder("runs/t.jsonl", run_id="episode-1")
model = create_tinker_model(base_model, recorder=recorder)
```

Each model call adds one record to the file. A record has these fields:

- `schema_version`, `record_id`: the version of the record layout and the
  unique ID of the record.
- `run_id`, `agent_id`: the run and the agent of the call.
- `timestamp`, `seq`: the time and the order of the call.
- `transport`, `method`, `model`: the transport, the client method, and the
  model name.
- `messages`, `tools`, `params`: the request. With `send_reasoning=True`, the
  messages have the reasoning that the backend put into them.
- `response`: the response message, with `tool_calls` and `reasoning_content`.
- `finish_reason`, `usage`, `latency_s`, `error`: the result of the call.
- `tinker`: data from the native transport. Other transports leave this field
  empty. The field contains:
  - the sampled token IDs (`completion_token_ids`)
  - the renderer config (`renderer`) and the base model
  - the number of prompt tokens (`prompt_token_count`) and a fingerprint of
    the prompt (`prompt_sha256`)
  - how the response ended (`termination`): `"stop_sequence"` if the sampled
    tokens end with the end token of the model and the response parsed, and
    `"malformed"` if not
  - the number of tool calls that the renderer could not parse.

  In the records of camel-tinker 0.2, `renderer` is a renderer name, which is
  a string. `train` renders the turns of these records again from text. See
  [Limitations](limitations.md).
- `num_choices`: the number of choices in the response.
- `alternatives`: the other choices of a request with `n > 1`. Each item has
  `response`, `finish_reason`, and `tinker`. For `n = 1`, the value is `null`.

## Identify the agents

Usually, many agents use the same model. To identify the calls of each agent,
use one of these two methods:

- **Method 1.** Give each agent its own backend with a fixed agent ID:
  `create_tinker_model(..., recorder=recorder, agent_id="critic")`. To load the
  model only one time, give the same `sampling_client=` to each backend.
- **Method 2.** Use one backend for all agents, and tag the calls of each agent:
  `with recorder.tag(agent_id="critic"): critic.step(...)`.

These rules apply:

- A fixed agent ID has priority over a tag.
- A tag is a context variable. An asyncio task that starts in the `with` block
  gets the tag. A new thread does not get the tag. Thus, set the tag in the
  thread.
- If you set `ChatAgent(step_timeout=...)`, CAMEL runs each step in a new
  thread. No tag gets to this thread. For these agents, use method 1, and use
  `recorder.new_run()` for the run IDs.
- If tags are in use and a call arrives without a tag, the recorder logs a
  warning one time.
- `recorder.new_run()` starts a new default run ID. `recorder.tag(run_id=...)`
  sets a run ID for one block.
- A lock for each file prevents mixed lines. Thus, you can use one recorder in
  many threads and asyncio tasks. Use a different file for each process.
- A record gets the run ID and the agent ID that apply when the call starts.
- The recorder only adds lines to the file. If the file ends with an incomplete
  line, the recorder starts the next record on a new line and logs a warning.
- If the recorder cannot write a record, the call raises that error. This
  occurs, for example, if the disk is full. Thus, a run that cannot record its
  calls stops.
- If the model call fails, the recorder records the error and raises it again.
