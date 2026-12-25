# Changelog

This file records all important changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

The next version is 0.4.0. It adds an option that sends the reasoning of the
earlier turns back to the model. The default behavior does not change.

### Added

- `create_tinker_model(..., send_reasoning=True)` for the native transport.
  CAMEL removes the reasoning of a turn when it sends the history to the model.
  With the option, the backend remembers the reasoning of each response, and it
  puts the reasoning into the turn again in later requests.
  - The renderer decides which reasoning stays in the prompt. `Qwen3` and
    `Qwen35` keep the reasoning of the tool rounds that follow the last user
    message. `Qwen38` and `Qwen4` keep all reasoning.
  - For these turns, the prompt of a turn starts with the prompt of the turn
    before it and with the tokens that the model sampled there. Thus, a
    program can train a conversation with reasoning as one sequence.
  - The records have the reasoning in their messages. `build_conversations`
    sets `"reasoning_sent": True`, and `train` makes the prompts of inference.
  - The requests have more prompt tokens.
- `camel_tinker.reasoning`: `ReasoningMemory`, `ReasoningClient`, and
  `AsyncReasoningClient`, which do this work for a client that has the shape
  of an OpenAI client.
- `TokenizerTokenCounter` counts the `reasoning_content` of a message. With
  `send_reasoning=True`, the counter of the backend also counts the reasoning
  that the backend adds. Thus, CAMEL keeps the context below its token limit.

### Known issues

- We tested `send_reasoning` only offline, with the real renderers and a real
  CAMEL agent. We did not examine how a model behaves with its earlier
  reasoning in the prompt.
- If CAMEL changes the history of an agent, for example with a context
  summary, the turns after the change get no reasoning back.

## [0.3.0] - 2026-12-25

This version changes camel-tinker to the renderers of the `tml-renderers`
package. tinker-cookbook 0.9.0 warns that version 0.10 removes the renderers
that camel-tinker 0.1 and 0.2 use. Thus, those versions do not operate with
tinker-cookbook 0.10.

This version changes the API, the records, and the prompts of some models.
Read "Changed" before you upgrade.

### Changed

- **The renderers come from `tml-renderers`.** The native transport and
  `train` use the renderers of this package, with the conversion functions of
  tinker-cookbook 0.9.
  - The requirements are `tinker-cookbook>=0.9`, `tml-renderers>=0.5.3`, and
    `torch>=2.11`. `tml-renderers` 0.5.3 does not import with torch 2.10.
  - A renderer contains its tokenizer. Thus, the native transport and `train`
    do not download a tokenizer from Hugging Face.
  - The default renderer of a base model comes from the registry of
    `tml-renderers`. A model that is not in the registry needs a renderer from
    you. The registry has no Llama model.
- **`renderer=` replaces `renderer_name=`.** A renderer of `tml-renderers` has
  settings, not a name. Change your code as follows:

  | Version 0.2 | Version 0.3 |
  | --- | --- |
  | `create_tinker_model(..., renderer_name="qwen3_5_disable_thinking")` | `create_tinker_model(..., renderer=renderers.Qwen35.disable_thinking())` |
  | `TrainConfig(..., renderer_name=...)` | `TrainConfig(..., renderer=...)` |
  | `train(..., renderer=...)` | `TrainConfig(..., renderer=...)` |
  | `result.renderer_name`, `plan.renderer_name` | `result.renderer_config`, `plan.renderer_config` |
  | `create_tinker_model(path, renderer_name=result.renderer_name)` | `create_tinker_model(path, renderer=result.renderer_config)` |

  - `renderers` is the module `tml_renderers.renderers`.
  - `renderer=` accepts a renderer or a renderer config. A renderer config is
    the dict that `renderer.to_config()` gives.
  - A renderer name (a string) raises `TypeError`.
  - The `"openai"` transport raises `ValueError` for a renderer. Version 0.2
    ignored `renderer_name` there.
  - A renderer no longer needs `base_model` in `create_tinker_model`.
- **The records.**
  - `tinker.renderer` is a renderer config (a dict). It was a name.
  - `tinker.termination` is `"stop_sequence"` or `"malformed"`. It is not
    `null` for a response that does not parse.
  - `train` renders the turns of a version 0.2 record again from text, because
    it cannot make the renderer of that record. The plan counts these examples
    as not exact.
- **The prompts.** We compared the old and the new renderers offline. See
  `docs/api-notes.md`.
  - `Qwen/Qwen4-35B-A3B`: the same tokens.
  - `Qwen/Qwen3.5-4B`: the new renderer declares a tool in the OpenAI form
    (`{"type": "function", "function": {...}}`). The old renderer wrote the
    function object only. This was 9 tokens more for one tool. A checkpoint
    that you trained with version 0.2 thus gets a different tool declaration.
  - Qwen3 and Qwen3.5: the new renderers keep the reasoning of the tool rounds
    that follow the last user message. This applies only if the caller sends
    the reasoning back. CAMEL does not send it back.
  - Qwen3.5 and Qwen3.8: the new renderers accept only one system message, and
    it must be the first message. This is the rule of the chat template of
    these models. For a different conversation, the native transport raises
    `ConversionError`, and `train` does not use the conversation.
- **Responses that do not parse.**
  - If text follows a tool call in a response, the call stays a tool call, and
    the text goes to the content. The termination of the response is
    `"malformed"`.
  - If a stop sequence of the caller ends a response, the response parses.
    Its termination is `"malformed"`, because the model did not write its end
    token.
- **Tool call IDs.** The parser gives each tool call an ID of the form
  `functions.add:0`. camel-tinker keeps it. If the conversation has this ID
  already, the call gets a new ID (`call_...`). Version 0.2 gave each Qwen
  tool call a new `call_...` ID.
- **`camel_tinker.rendering`.**
  - Removed: `resolve_renderer_name`.
  - `load_renderer(base_model, renderer=None)` takes a renderer or a renderer
    config in the place of a name.
  - `to_renderer_messages(messages, tools)` has no renderer argument.
  - `conversation_to_examples` and `conversation_to_checked_examples` have no
    `renderer_name` argument.
  - New: `render_prompt`, `parse_completion`, `renderer_config`,
    `describe_renderer`, and `stop_sequences`.
- **`camel_tinker.native`.** `TinkerChatClient` and `AsyncTinkerChatClient`
  have no `renderer_name` argument. The property `renderer_config` replaces
  `renderer_name`.
- `create_tinker_model` makes the renderer before it makes a sampling client,
  if it knows the base model. Thus, a base model without a renderer stops the
  call before it uses Tinker. For a checkpoint path without `base_model=`, the
  backend first gets the base model from Tinker.
- `TokenizerTokenCounter` accepts the tokenizer of a renderer. It also accepts
  a tokenizer of the Hugging Face type, as before.

### Added

- Offline tests for the Qwen4 renderer. All offline tests now use the real
  renderers with their real tokenizers.
- A test for each renderer setting that we test: an example that `train`
  renders again from text starts with the prompt of the native transport.
- A `Dockerfile` that runs the checks in a clean Linux environment, and a CI
  job that builds it and runs it without a network.
- CI runs each week. A deprecation warning for the code of camel-tinker is an
  error in the tests. Thus, CI fails before tinker-cookbook removes a name
  that camel-tinker uses.

### Fixed

- The Qwen3 renderer no longer adds a newline when `train` renders a turn again
  that has reasoning and a tool call. This was a known issue of version 0.1.0.
  It affected the records of the `"openai"` transport.

### Known issues

The known issues of version 0.2.0 apply to this version too, with these
changes:

- We could not test tinker-cookbook 0.10, because it was not released on
  2026-12-25. camel-tinker uses no name that tinker-cookbook 0.9.0 marks as
  deprecated.
- The live tests ran with two models, `Qwen/Qwen3.5-4B` and
  `Qwen/Qwen4-35B-A3B`, on 2026-12-25. The ten tests passed with each model.
- In version 0.1.0, the two transports declared a tool in a different form
  for `Qwen/Qwen3.5-4B`. We no longer see this difference. In the live tests,
  the endpoint and the renderer counted the same number of prompt tokens for
  the same request. We cannot see the prompt of the server.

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

[Unreleased]: https://github.com/muuki2/camel-tinker/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/muuki2/camel-tinker/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/muuki2/camel-tinker/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/muuki2/camel-tinker/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/muuki2/camel-tinker/releases/tag/v0.1.0
