# camel-tinker

[![CI](https://github.com/muuki2/camel-tinker/actions/workflows/ci.yml/badge.svg)](https://github.com/muuki2/camel-tinker/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/camel-tinker)](https://pypi.org/project/camel-tinker/)
[![Python](https://img.shields.io/pypi/pyversions/camel-tinker)](https://pypi.org/project/camel-tinker/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/muuki2/camel-tinker/blob/main/LICENSE)

**Train CAMEL-AI agents on their own trajectories, with Tinker.**

camel-tinker connects [CAMEL-AI](https://github.com/camel-ai/camel) agents to
[Tinker](https://tinker-docs.thinkingmachines.ai). Tinker is the LoRA training
API from Thinking Machines. You run your agents on a Tinker model, record each
model call, and train the model on the records. Then the agents use the new
checkpoint.

![The camel-tinker loop: run, record, make a dataset, train](https://raw.githubusercontent.com/muuki2/camel-tinker/main/docs/assets/loop.svg)

## Why camel-tinker

When you train a model on agent data, the training data must be the data that
the model saw and wrote. This is frequently not true:

- An agent framework changes the history between model calls.
- A server and a client can use different chat templates.
- A tokenizer can make different tokens from the text of a response.

The model then learns a format that it did not write, and no error tells you.

camel-tinker prevents this problem:

- **The same tokens.** The native transport records the token IDs that Tinker
  sampled. `train` uses these tokens. It does not make them again from text.
- **The same prompts.** The native transport and `train` use the same renderer,
  from the `tml-renderers` package of Thinking Machines. The transport also
  records a fingerprint of each prompt. `train` compares the prompts and gives
  the number of examples that are exact.
- **A limit on cost.** A dry run shows the training plan and does not call
  Tinker. `max_train_tokens` is a hard limit on the training tokens.

camel-tinker is general. It contains no code for one specific
self-improvement method. You can use it as the base of a loop, for example
prompt optimization, rejection sampling, or self-distillation.

> **WARNING: Tinker charges for each token that it samples and trains.**
> Before you start, do these steps:
>
> - Use a small model for tests.
> - Set `max_tokens` on requests.
> - Do a dry run first: `train(..., dry_run=True)`.
> - Set `TrainConfig.max_train_tokens` to the maximum number of training
>   tokens that you agree to pay for.

## Install

You need these items:

- Python 3.11 or later. `tinker` and `tinker-cookbook` require Python 3.11.
- A Tinker account with credit, and its API key. You need the key only for
  calls to Tinker. For the account and the key, see the
  [Tinker documentation](https://tinker-docs.thinkingmachines.ai).

> **This page describes version 0.3.0, which is not on PyPI yet.** PyPI has
> version 0.2.1. That version selects the renderer with `renderer_name=`, and
> it does not operate with tinker-cookbook 0.10. To use version 0.3.0 now,
> install the newest code from GitHub (see below).

1. Install camel-tinker:

   ```bash
   pip install camel-tinker
   ```

   tinker-cookbook needs PyTorch, which is a large download. If you do not
   need a GPU, install the CPU version of PyTorch first:

   ```bash
   pip install --index-url https://download.pytorch.org/whl/cpu torch
   ```

2. Put your API key in the environment:

   ```bash
   export TINKER_API_KEY=tml-...
   ```

   A Tinker API key starts with `tml-`. Make sure that the value contains this
   prefix. camel-tinker does not write the key to a file or to a log.

camel-tinker installs `mcp` version 1. camel-ai 0.2.90 does not import with
`mcp` 2.x. Thus, do not upgrade `mcp` until camel-ai supports version 2.

camel-tinker requires tinker-cookbook 0.9 or later. The native transport and
`train` need no model download, because each renderer contains its tokenizer.

To install the newest code from GitHub, use this command:

```bash
pip install "camel-tinker @ git+https://github.com/muuki2/camel-tinker"
```

To install a release from GitHub, add its tag to the URL, for example
`@v0.2.1`.

## Quickstart

The example that follows does these steps:

1. It runs a calculator agent on two questions and records the model calls.
2. It makes the conversations.
3. It does a dry run, then it trains.
4. It loads the new checkpoint.

```python
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool

from camel_tinker import (
    TrainConfig,
    TrajectoryRecorder,
    build_conversations,
    create_tinker_model,
    train,
)


def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a (int): The first integer.
        b (int): The second integer.
    """
    return a + b


base_model = "Qwen/Qwen3.5-4B"  # A chat model with tool support.
recorder = TrajectoryRecorder("runs/trajectories.jsonl")
model = create_tinker_model(base_model, recorder=recorder, model_config_dict={"max_tokens": 1024})

for question in ["What is 17 + 25?", "What is 120 + 7?"]:
    recorder.new_run()  # One run for each question.
    agent = ChatAgent(system_message="Use the add tool.", model=model, tools=[FunctionTool(add)])
    with recorder.tag(agent_id="calculator"):
        agent.step(question)

conversations = build_conversations(recorder.path)
config = TrainConfig(base_model=base_model, max_train_tokens=50_000, lora_rank=8)
print(train(conversations, config, dry_run=True).plan.summary())  # No calls to Tinker.

result = train(conversations, config)  # This costs money.
tuned = create_tinker_model(
    result.sampler_path, base_model=base_model, renderer=result.renderer_config
)
```

The backend and `train` use the default renderer of the base model. To use
other settings, for example a model that does not think, give the same renderer
to the two:

```python
from tml_renderers import renderers

no_thinking = renderers.Qwen35.disable_thinking()
model = create_tinker_model(base_model, renderer=no_thinking, recorder=recorder)
config = TrainConfig(base_model=base_model, renderer=no_thinking, max_train_tokens=50_000)
```

To train the same adapter further after the next runs, give the checkpoint to
the next call of `train`:

```python
from dataclasses import replace

second = train(new_conversations, replace(config, resume_from=result.sampler_path))
```

The script
[`examples/minimal_loop.py`](https://github.com/muuki2/camel-tinker/blob/main/examples/minimal_loop.py)
does the same loop from the command line:

```bash
# Sample, record, and do a dry run:
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B python examples/minimal_loop.py

# Also train, load the checkpoint, and ask one question:
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B python examples/minimal_loop.py --train
```

The script samples from Tinker in the two modes. Sampling costs money.

The plan is one paragraph. On 2026-12-25, the live tests printed this plan for
a small run with `Qwen/Qwen3.5-4B`:

```text
2 conversations (1 train, 1 validation) -> 2 train and 2 validation examples
(0 skipped). Per epoch: 851 train tokens (134 with loss), 875 validation
tokens. 2 epoch(s) x 2 step(s) of up to 1 examples = 3452 tokens; cap 20000
(within budget). Renderer: Qwen35(strip_thinking_from_history=True,
enable_thinking=True). Compared with inference: 4 of 4 examples are exact, 0
have a different prompt.
```

The last sentence of the plan is the comparison with inference.

For the cost of the script: on 2026-12-21, with version 0.2 and
`Qwen/Qwen4-35B-A3B`, the script with `--train` used 2,878 prompt tokens, 441
response tokens, and 6,622 training tokens.

## Features

- **Two transports.** A transport is the method that the backend uses to
  connect to Tinker. The `"native"` transport uses the Tinker SDK and gives
  exact training data. The `"openai"` transport uses the Tinker
  OpenAI-compatible endpoint.
- **Tool calls.** The native transport changes the tool calls of the model into
  OpenAI `tool_calls`. One response can contain more than one tool call.
- **No tokenizer download.** Each renderer contains the tokenizer of its model
  family. Thus, a dry run of `train` operates without a network connection.
- **Synchronous and asynchronous agents.** `ChatAgent.step` and
  `ChatAgent.astep` operate with the two transports.
- **One recorder for many agents.** Each record has a run ID and an agent ID.
  The recorder is safe in threads and in asyncio tasks.
- **A dataset for each agent.** `build_conversations` makes one conversation
  for each agent in each run. It keeps the tool calls, the tool results, and
  the reasoning.
- **Training with a plan.** `train` supports a validation split, a dry run, and
  a hard limit on training tokens. The plan compares each example with
  inference.
- **Training that continues.** A run can train the adapter of an earlier
  checkpoint further.
- **Type hints.** The package has type hints for all public functions.

## Tested models

| Model | Default renderer | Offline tests | Live tests on 2026-12-25 |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | `Qwen35` | Yes | 10 of 10 passed |
| `Qwen/Qwen4-35B-A3B` | `Qwen4` | Yes | 10 of 10 passed |
| `Qwen/Qwen3.8-27B` | `Qwen38` | Yes | Not run |
| `Qwen/Qwen3-8B` | `Qwen3` | Yes | Not possible. On 2026-12-21, Tinker did not sample from this model. |

The offline tests make sure that the training examples are the same as the
inference prompts and the sampled tokens, token by token. They use the real
renderers with their real tokenizers. The live tests make sure of this on the
Tinker service.

In the live tests, each training example of the native transport was exact.
For the two models, the Tinker OpenAI-compatible endpoint and the renderer also
counted the same number of prompt tokens for the same request.

Version 0.3 uses the renderers of `tml-renderers`. Version 0.2 used the
renderers of tinker-cookbook 0.8. For `Qwen/Qwen4-35B-A3B`, the two give the
same tokens in our comparison. For `Qwen/Qwen3.5-4B`, the new renderer writes
the tool declaration differently. See
[Limitations](https://github.com/muuki2/camel-tinker/blob/main/docs/limitations.md).

For a different model, do a dry run first. Then read
`plan.num_exact_examples` and `plan.num_prompt_mismatches`. Tools need a chat
model with a renderer that supports tools.

## Documentation

| Page | Contents |
| --- | --- |
| [Transports](https://github.com/muuki2/camel-tinker/blob/main/docs/transports.md) | The two methods to connect to Tinker, and how to select one. |
| [Record trajectories](https://github.com/muuki2/camel-tinker/blob/main/docs/recording.md) | The fields of a record, and how to identify the agents. |
| [Make a dataset](https://github.com/muuki2/camel-tinker/blob/main/docs/dataset.md) | How `build_conversations` makes conversations from the records. |
| [Train](https://github.com/muuki2/camel-tinker/blob/main/docs/training.md) | How `train` operates, and how to continue from a checkpoint. |
| [Limitations](https://github.com/muuki2/camel-tinker/blob/main/docs/limitations.md) | What camel-tinker does not do, and the known differences. |
| [Development](https://github.com/muuki2/camel-tinker/blob/main/docs/development.md) | The checks, the offline tests, and the live tests. |
| [API notes](https://github.com/muuki2/camel-tinker/blob/main/docs/api-notes.md) | The dependency APIs that camel-tinker uses, and the results of the live tests. |
| [Changelog](https://github.com/muuki2/camel-tinker/blob/main/CHANGELOG.md) | The changes in each version, and the known issues. |

The [documentation index](https://github.com/muuki2/camel-tinker/blob/main/docs/README.md#terms)
has a list of the terms, for example "run", "record", and "checkpoint". For
CAMEL agents, see the [CAMEL documentation](https://docs.camel-ai.org).

## Limitations

These are the most important limitations. For the full list, see
[Limitations](https://github.com/muuki2/camel-tinker/blob/main/docs/limitations.md).

- **If you train on the records, use the native transport.** The `"openai"`
  transport returns only text. Training data from this transport can be
  different from inference.
- **camel-tinker supports only text.** It does not support image content or
  audio content.
- **The native transport supports only the parts of the OpenAI API that agents
  use.** It does not support streaming or `response_format`.
- **Each assistant turn is one training example.** Thus, the token cost
  increases with the square of the number of turns.
- **Tinker does not sample from each model that it trains.** An agent cannot
  use a model that Tinker does not sample from.

## Status

camel-tinker is in the alpha stage. The API can change between minor versions.
The [changelog](https://github.com/muuki2/camel-tinker/blob/main/CHANGELOG.md)
records each change. The public API is the list of names in
`camel_tinker.__all__`.

CI runs the tests on Python 3.11, 3.12, and 3.13. It uses the newest versions
of the dependencies and the lowest versions that the package permits. On
2026-12-25, these were camel-ai 0.2.90, tinker 0.43.0, tinker-cookbook 0.9.0,
and tml-renderers 0.5.3. CI also runs each week, because a new version of a
dependency can break the package.

tinker-cookbook removes a deprecated name one minor version after it starts to
warn. Thus, the tests fail on each deprecation warning for the code of
camel-tinker. camel-tinker 0.2 and earlier versions do not operate with
tinker-cookbook 0.10.

## Contribute and report problems

- To report a problem, open an issue at
  <https://github.com/muuki2/camel-tinker/issues>.
- Do not put an API key or private trajectory data in a report.
- An error message from Tinker can contain the name of your organization. This
  name can be your email address. Remove it before you put the message in a
  report.
- To change the code, see
  [CONTRIBUTING.md](https://github.com/muuki2/camel-tinker/blob/main/CONTRIBUTING.md).
- To report a security problem, see
  [SECURITY.md](https://github.com/muuki2/camel-tinker/blob/main/SECURITY.md).

## Acknowledgements

camel-tinker uses [CAMEL-AI](https://github.com/camel-ai/camel), the
[Tinker SDK](https://tinker-docs.thinkingmachines.ai),
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook),
and [tml-renderers](https://pypi.org/project/tml-renderers/).

camel-tinker is an independent project. It is not a product of CAMEL-AI.org or
of Thinking Machines.

## License

Apache-2.0. See
[LICENSE](https://github.com/muuki2/camel-tinker/blob/main/LICENSE).
