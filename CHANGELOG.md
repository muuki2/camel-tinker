# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

First version, 0.1.0.

### Added

- `create_tinker_model`: a CAMEL model backend for a Tinker base model or
  `tinker://` checkpoint, over two transports. `"native"` samples with the
  Tinker SDK and renders with the tinker-cookbook renderer. `"openai"` uses
  Tinker's OpenAI-compatible endpoint.
- `TinkerChatClient` and `AsyncTinkerChatClient`: OpenAI-client-shaped
  wrappers around Tinker's `SamplingClient`. They parse tool calls into
  OpenAI `tool_calls`, keep unparseable calls as text, and return the sampled
  token ids with each completion.
- `TrajectoryRecorder`: JSONL recording of every chat completion, with run and
  agent tagging that is safe across threads and asyncio tasks.
- `build_conversations`: one training conversation per agent per run from
  recorded calls. Tool calls and results are kept, reasoning and sampled tokens
  are restored, and an optional message transform runs before training.
- `train` and `TrainConfig`: LoRA fine-tuning on Tinker with loss on assistant
  tokens only, a validation split, a hard cap on training tokens and a dry run.
  It returns a sampler checkpoint path.
- `examples/minimal_loop.py`: run, record, train, reload and ask.
- Offline tests with fake Tinker and OpenAI clients, including a test that
  training examples match inference prompts token for token. Live tests run
  behind `--run-live`.
- `docs/api-notes.md`: the dependency APIs this package relies on, as verified.

### Known issues

- camel-ai 0.2.90 needs `mcp<2` to import (pinned in `constraints.txt`).
- tinker-cookbook 0.8.2's Qwen3 renderer adds a newline before a tool call
  that follows reasoning. Data recorded over the `"openai"` transport is
  re-rendered and affected; the native transport is not.
