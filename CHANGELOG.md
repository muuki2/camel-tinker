# Changelog

This file records all important changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.2] - 2026-12-25

This version changes one requirement. The behavior is the behavior of version
0.2.0.

### Changed

- The requirement for tinker-cookbook is now `>=0.8.2,<0.10`. tinker-cookbook
  0.9.0 warns that version 0.10 removes the module `tinker_cookbook.renderers`.
  camel-tinker imports this module. Thus, camel-tinker 0.2.1 and earlier
  versions cannot operate with tinker-cookbook 0.10. With the limit, an
  installation gets a version of tinker-cookbook that operates.
- All offline tests pass with tinker-cookbook 0.9.0.

### Fixed

- The type check (`mypy`) passes with tinker-cookbook 0.9.0. One return value
  had the type `Any` with this version.

### Known issues

- camel-tinker does not operate with tinker-cookbook 0.10 or later. A later
  version of camel-tinker will use the renderers of the `tml-renderers`
  package, which replace the removed module.
- With tinker-cookbook 0.9, the import of camel-tinker gives a
  `DeprecationWarning`. The results do not change.

## [0.2.1] - 2026-12-21

This version changes the documentation and the packaging. The code is the
code of version 0.2.0.

### Added

- camel-tinker is on PyPI. To install it, use `pip install camel-tinker`.
- A workflow that uploads each release to PyPI with trusted publishing. Each
  upload needs the approval of a maintainer.
- Guides in `docs/`: transports, recording, datasets, training, limitations,
  and development. `docs/README.md` is the index.

### Changed

- The README is a short first page: the purpose, a diagram of the loop, the
  installation, a quickstart, the features, and the tested models. The details
  moved to the guides in `docs/` without a change of their content.
- The docstrings use simplified technical English, as the other documents do.
  The code did not change.
- An offline test examines a response that has two tool calls.

## [0.2.0] - 2026-12-21

### Added

- `TrainConfig.resume_from`. A run can train the adapter of an earlier
  checkpoint further. It accepts the sampler path or the state path of an
  earlier result. `train` refuses a checkpoint of a different base model before
  it trains.
- `TrainConfig.save_state` and `TrainResult.state_path`. A run can save its
  training state also. The Tinker SDK documents the state path as the path to
  continue from.
- `TrainingPlan.resume_from`. `plan.summary()` shows the checkpoint that a run
  continues from.
- A live test for a run that continues from a checkpoint. On 2026-12-21, the
  ten live tests passed with `Qwen/Qwen3.5-4B` and with `Qwen/Qwen4-35B-A3B`.
- The offline tests for the exact match with inference also examine the
  renderer of Qwen3.8.

### Changed

- The docs give the camel-ai reports for the history order problem and for the
  `mcp` import problem, and the state of the corrections on 2026-12-21.
- The docs give the results of the live tests for two models, and they say that
  Tinker does not sample from `Qwen/Qwen3-8B`.
- The examples in the docstrings name `Qwen/Qwen3.5-4B`.

### Known issues

The known issues of version 0.1.0 apply to this version too, with these
changes:

- `train` can continue from a checkpoint. It cannot continue a run that stopped
  before the end.
- The live tests ran with two models, `Qwen/Qwen3.5-4B` and
  `Qwen/Qwen4-35B-A3B`.
- For `Qwen/Qwen4-35B-A3B`, the two transports declare a tool in the same form.
  `Qwen/Qwen3.5-4B` has this difference.

## [0.1.0] - 2026-12-21

This is the first version.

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
  - They return the sampled token IDs and a fingerprint of the prompt with
    each completion.
  - They support `n`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
    `stop`, and `timeout`.
  - They refuse values that Tinker cannot sample, for example `max_tokens=0`.
  - They log a warning for `extra_body`, because it does not change the chat
    template.
- `TrajectoryRecorder`. It records each chat completion to a JSONL file.
  - It tags each record with a run and an agent.
  - It is safe in threads and asyncio tasks.
  - It records all choices of a request with `n > 1`.
  - It logs a warning if tags are in use and a call arrives without a tag.
  - It starts a record on a new line if the file ends with an incomplete line.
    Thus, a record that follows an interrupted write is not lost.
  - A record gets the run and the agent that apply when the call starts.
  - It records text that UTF-8 cannot contain, for example a lone surrogate.
  - If it cannot record a failed call, it raises the error of the call, not
    the error of the write.
  - It refuses an asynchronous client in a synchronous wrapper before it
    calls the model.
- `build_conversations`. It makes one training conversation for each agent in
  each run.
  - It keeps tool calls and tool results.
  - It gets back the reasoning and the sampled tokens.
  - It keeps identical requests as separate samples.
  - By default, it does not train on truncated or malformed responses.
  - It uses each record one time, and it ignores an incomplete last line.
  - An optional transform can change the messages before training.
  - It marks reasoning that the caller sent back to the model. Training then
    keeps this reasoning in the history.
  - A turn with content that is not text does not stop the other conversations.
  - It refuses records with a newer layout than it can read.
- `save_conversations` and `load_conversations`. `save_conversations` replaces
  the file only after it wrote all conversations.
- `train` and `TrainConfig`. They train a LoRA adapter on Tinker.
  - The loss applies only to assistant tokens.
  - They support a validation split, a hard limit on training tokens, and a
    dry run.
  - `train` gives a sampler checkpoint path.
  - The plan compares each example with inference. It gives the number of
    examples that are exact and the number of prompts that are different.
  - `TrainConfig` refuses a checkpoint lifetime below the Tinker minimum of one
    hour. Thus, the error occurs before the run costs money.
- `examples/minimal_loop.py`. It runs, records, trains, loads the checkpoint,
  and asks one question.
- Offline tests with fake Tinker clients and a fake OpenAI client. One test
  makes sure that the training examples and the inference prompts are the same,
  token by token. This test uses the Qwen3 renderers and the Qwen3.5 renderers.
- Live tests. They run only with `--run-live`.
  - On 2026-12-21, they passed on the Tinker service with `Qwen/Qwen3.5-4B`.
  - The test configuration removes the API key from the test reports.
- `docs/api-notes.md`. It lists the dependency APIs that camel-tinker uses, as
  we verified them.

### Known issues

- camel-ai 0.2.90 needs `mcp<2` to import. The package requirements contain
  this limit.
- `train` always starts from the base model. It cannot continue from a
  checkpoint.
- The live tests ran with one model only, `Qwen/Qwen3.5-4B`. See "Live test
  results" in `docs/api-notes.md`.
- The two transports do not declare a tool in the same form. Thus, the prompt
  of the `"openai"` transport is not the prompt that training makes. See "Tool
  declaration difference" in `docs/api-notes.md`.
- camel-ai 0.2.90 changes the order of the history after a step with two or
  more tool rounds. `build_conversations` then makes two conversations for that
  agent. The training data stays the same as the data that the model saw.
- Tags do not get to the thread that CAMEL starts for
  `ChatAgent(step_timeout=...)`. Use a fixed agent ID for these agents.
- The tinker-cookbook Qwen3 renderer (versions 0.8.2 and 0.8.4) adds a newline
  before a tool call that follows reasoning. Training renders the data from the
  `"openai"` transport again, so this newline affects that data. The native
  transport is not affected.

[Unreleased]: https://github.com/muuki2/camel-tinker/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/muuki2/camel-tinker/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/muuki2/camel-tinker/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/muuki2/camel-tinker/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/muuki2/camel-tinker/releases/tag/v0.1.0
