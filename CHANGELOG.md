# Changelog

This file records all important changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

This is the first version, 0.1.0.

### Added

- `create_tinker_model`. This function gives a CAMEL model backend for a
  Tinker base model or a `tinker://` checkpoint. It has two transports:
  - `"native"` samples with the Tinker SDK and renders with the tinker-cookbook
    renderer.
  - `"openai"` uses the Tinker OpenAI-compatible endpoint.
- `TinkerChatClient` and `AsyncTinkerChatClient`. These clients have the shape
  of an OpenAI client and use the Tinker `SamplingClient`.
  - They parse tool calls into OpenAI `tool_calls`.
  - They keep a tool call that they cannot parse as text.
  - They return the sampled token IDs with each completion.
- `TrajectoryRecorder`. It records each chat completion to a JSONL file.
  - It tags each record with a run and an agent.
  - It is safe in threads and asyncio tasks.
  - It records all choices of a request with `n > 1`.
  - It logs a warning if tags are in use and a call arrives without a tag.
  - It starts a record on a new line if the file ends with an incomplete line.
    Thus, a record that follows an interrupted write is not lost.
- `build_conversations`. It makes one training conversation for each agent in
  each run.
  - It keeps tool calls and tool results.
  - It gets back the reasoning and the sampled tokens.
  - It keeps identical requests as separate samples.
  - By default, it does not train on truncated or malformed responses.
  - It uses each record one time, and it ignores an incomplete last line.
  - An optional transform can change the messages before training.
- `train` and `TrainConfig`. They train a LoRA adapter on Tinker.
  - The loss applies only to assistant tokens.
  - They support a validation split, a hard limit on training tokens, and a
    dry run.
  - `train` gives a sampler checkpoint path.
- `examples/minimal_loop.py`. It runs, records, trains, loads the checkpoint,
  and asks one question.
- Offline tests with fake Tinker clients and a fake OpenAI client. One test
  makes sure that the training examples and the inference prompts are the same,
  token by token. This test uses the Qwen3 renderers and the Qwen3.5 renderers.
- Live tests. They run only with `--run-live`.
- `docs/api-notes.md`. It lists the dependency APIs that camel-tinker uses, as
  we verified them.

### Known issues

- camel-ai 0.2.90 needs `mcp<2` to import. `constraints.txt` contains this pin.
- camel-ai 0.2.90 changes the order of the history after a step with two or
  more tool rounds. `build_conversations` then makes two conversations for that
  agent. The training data stays the same as the data that the model saw.
- Tags do not get to the thread that CAMEL starts for
  `ChatAgent(step_timeout=...)`. Use a fixed agent ID for these agents.
- The tinker-cookbook 0.8.2 Qwen3 renderer adds a newline before a tool call
  that follows reasoning. Training renders the data from the `"openai"`
  transport again, so this newline affects that data. The native transport is
  not affected.
