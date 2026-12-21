# camel-tinker

camel-tinker connects [CAMEL-AI](https://github.com/camel-ai/camel) agents to
[Tinker](https://tinker-docs.thinkingmachines.ai). Tinker is the LoRA training
API from Thinking Machines. With camel-tinker, you can train agents on their
own trajectories.

## What camel-tinker does

camel-tinker has three functions:

1. **Run.** `create_tinker_model` gives a CAMEL model backend. The backend uses
   a Tinker base model or a Tinker checkpoint.
2. **Record.** `TrajectoryRecorder` writes each model request and each model
   response to a JSONL file. Each record has a run ID and an agent ID.
3. **Train.** `build_conversations` makes one conversation for each agent in
   each run. `train` uses these conversations to train a LoRA adapter on
   Tinker. `train` gives a checkpoint path, and `create_tinker_model` can load
   this path.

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
>
> The offline tests do not connect to Tinker.

## Terms

This document uses these terms:

- **Run**: one execution of your agents, for example one episode.
- **Turn**: one response from the model to one request.
- **Record**: one line in the JSONL file. One record is one model call.
- **Transport**: the method that the backend uses to connect to Tinker.
- **Checkpoint**: a LoRA sampler checkpoint on Tinker. Its path starts with
  `tinker://`.

## Requirements

- Python 3.11 or later. `tinker` and `tinker-cookbook` require Python 3.11.
- A Tinker account with credit, and its API key. You need the key only for
  calls to Tinker.
- Access to Hugging Face for the model tokenizer. The native transport and
  `train` download the tokenizer at the first use. This download is free.

## Install

1. Install camel-tinker:

   ```bash
   pip install "camel-tinker @ git+https://github.com/muuki2/camel-tinker"
   ```

   This command installs the newest code. To install a release, add its tag:

   ```bash
   pip install "camel-tinker @ git+https://github.com/muuki2/camel-tinker@v0.1.0"
   ```

   To install from a local copy, use `pip install -e .` in the repository.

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
   prefix. The Tinker SDK refuses a value that does not have it.

   The `"openai"` transport reads the key from this variable. For the native
   transport and for `train`, the Tinker SDK reads the key. The SDK uses this
   variable. If the variable is not set, the SDK uses the credentials that it
   stored. camel-tinker does not write the key to a file or to a log.

camel-tinker installs `mcp` version 1. camel-ai 0.2.90 does not import with
`mcp` 2.x. Thus, do not upgrade `mcp` until camel-ai supports version 2.

For development, see [Development](#development).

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
    result.sampler_path, base_model=base_model, renderer_name=result.renderer_name
)
```

The script `examples/minimal_loop.py` does the same loop:

```bash
# Sample, record, and do a dry run:
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B python examples/minimal_loop.py

# Also train, load the checkpoint, and ask one question:
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B python examples/minimal_loop.py --train
```

The script samples from Tinker in the two modes. Sampling costs money.

## Transports

`create_tinker_model(model, transport=...)` always gives the CAMEL class
`OpenAICompatibleModel`. Only the client in the backend is different.

| | `"native"` (default) | `"openai"` |
| --- | --- | --- |
| Connection to Tinker | Tinker SDK `SamplingClient` | Tinker OpenAI-compatible endpoint (beta) |
| Chat template | tinker-cookbook renderer, in your process | Tinker server |
| Tool calls | The renderer parses the model text. | The endpoint returns `tool_calls`. |
| Sampled token IDs in the records | Yes | No. The endpoint returns only text. |
| Training data | Exact: the inference prompt, then the sampled tokens. | Rendered again from text. It can be different from inference. See [Limitations](#limitations). |
| Value of `model` | Base model name or checkpoint path | Checkpoint path. In the live tests, the endpoint also accepted a base model name. The Tinker documentation does not describe this. |
| Streaming, `response_format`, forced `tool_choice` | Not supported. They raise an error. | Supported if the endpoint supports them. |
| Downloads | The model tokenizer, from Hugging Face | A tiktoken encoding for the default CAMEL token counter. To prevent this download, set `token_counter=`. |

Select the transport as follows:

- If you train on the records, use `"native"`. The native transport makes
  the prompt with the same renderer as `train`. It also keeps the exact sampled
  tokens. As a result, the training data is the same as the data that the model
  saw and wrote. `tests/test_render_match.py` examines this token by token, for
  a conversation with tool calls. The test uses the Qwen3 renderers and the
  Qwen3.5 renderers.
- Use `"openai"` for tools that support only the OpenAI API. You can also use it
  to compare results with the native transport.

The default endpoint URL is
`https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`. To
change it, set `base_url=` or the environment variable `TINKER_OPENAI_BASE_URL`.

## Record trajectories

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
- `messages`, `tools`, `params`: the request.
- `response`: the response message, with `tool_calls` and `reasoning_content`.
- `finish_reason`, `usage`, `latency_s`, `error`: the result of the call.
- `tinker`: data from the native transport. Other transports leave this field
  empty. The field contains:
  - the sampled token IDs (`completion_token_ids`)
  - the renderer and the base model
  - the number of prompt tokens (`prompt_token_count`) and a fingerprint of
    the prompt (`prompt_sha256`)
  - how the response ended (`termination`)
  - the number of tool calls that the renderer could not parse.
- `num_choices`: the number of choices in the response.
- `alternatives`: the other choices of a request with `n > 1`. Each item has
  `response`, `finish_reason`, and `tinker`. For `n = 1`, the value is `null`.

### Identify the agents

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

## Make a dataset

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
- If your program does send the reasoning back, `build_conversations` sets
  `"reasoning_sent": True` on that turn. Training then keeps the reasoning in
  the history, as the model saw it.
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

## Train

```python
config = TrainConfig(
    base_model="Qwen/Qwen3.5-4B",  # The model that sampled the conversations.
    max_train_tokens=200_000,  # Hard limit. See the list below.
    lora_rank=32,
    learning_rate=1e-4,
    epochs=1,
    batch_size=8,
    validation_split=0.1,  # The split is by conversation.
)
plan = train(conversations, config, dry_run=True).plan
print(plan.summary())
result = train(conversations, config)
result.sampler_path  # tinker://<run>/sampler_weights/<name>
```

`train` operates as follows:

- Each trainable assistant turn is one training example. The example contains
  the prompt that the model saw for that turn, then the turn. The loss applies
  only to the tokens of the turn.
- `train` uses the renderer `config.renderer_name`. If you do not set it,
  `train` uses the renderer that tinker-cookbook recommends for the base model.
  The native transport selects its renderer in the same way. Thus, use the
  default for both, or set the same name for both.
- `max_train_tokens` is a hard limit on all tokens that the run sends to the
  Tinker training API. The limit includes the forward-backward passes of all
  epochs and the validation forward passes.
- If the plan is more than the limit, `train` raises `TokenBudgetExceeded`.
  This occurs before `train` creates a training client. `train` also examines
  the limit again before each batch.
- `dry_run=True` makes all examples and reports the counts and the planned
  tokens. It does not call Tinker. It loads the tokenizer from Hugging Face. This
  download is free.
- A dry run does not raise `TokenBudgetExceeded`. Read `plan.within_budget`.
- The plan compares each example with inference:
  - `plan.num_exact_examples` is the number of examples that are the same as
    inference. The prompt agrees with the fingerprint that the native transport
    recorded, and the turn is the sampled tokens.
  - `plan.num_prompt_mismatches` is the number of examples with a prompt that is
    different from the recorded prompt. This is correct if your `transform`
    changed an earlier message. If not, training does not show the model what
    it saw at inference.
  - `plan.summary()` shows the two numbers. `train` logs a warning if there is
    a mismatch.
- `train` saves the checkpoint with `save_weights_for_sampler`. To delete a test
  checkpoint automatically, set `checkpoint_ttl_seconds`. The minimum is 3600.
- If a Tinker call fails during training, `train` raises that error and saves
  no checkpoint. Tinker charges for the tokens that the run sent before the
  error.

### Continue from a checkpoint

Usually, `train` makes a new LoRA adapter on the base model. To train an
adapter further, give the checkpoint of an earlier run to the next run:

```python
from dataclasses import replace

first = train(conversations, config)
# Run the agents on first.sampler_path, record them, and make new conversations.
second = train(new_conversations, replace(config, resume_from=first.sampler_path))
second.sampler_path  # A new checkpoint. The first checkpoint does not change.
```

A run with `resume_from` operates as follows:

- It trains the adapter of the checkpoint. It does not make a new adapter.
  Thus, it does not use `lora_rank`. The adapter keeps its rank.
- The checkpoint must come from `config.base_model`. `train` gets the base
  model of the checkpoint from Tinker. If it is a different base model, `train`
  raises `ValueError` before it trains.
- The optimizer starts new. `train` does not restore the optimizer state of the
  earlier run.
- `plan.summary()` shows the checkpoint.
- `resume_from` accepts the `sampler_path` or the `state_path` of an earlier
  result:
  - The Tinker SDK documents the state path for this function. To get a state
    path, set `save_state=True`. `train` then saves the training state also,
    and gives it as `result.state_path`.
  - In the live tests, Tinker accepted the sampler path too. Thus,
    `save_state` is off by default.

## Limitations

- **Training data from the `"openai"` transport can be different from
  inference.** The endpoint returns only text. Thus, `train` renders these
  turns again with the tinker-cookbook renderer. We found two differences:
  - For Qwen3 thinking models, tinker-cookbook adds one newline more than the
    Hugging Face template. We found this in versions 0.8.2 and 0.8.4. This
    newline comes before a tool call that follows reasoning. The trained model
    then learns a format that the model did not write.
  - For `Qwen/Qwen3.5-4B`, the endpoint and the tinker-cookbook renderer
    declare a tool differently. In the live test, the endpoint counted 9 more
    prompt tokens than the renderer for the same request with one tool. Thus,
    the training prompt is not the prompt that the endpoint used. For
    `Qwen/Qwen4-35B-A3B`, the two counts were equal.

  For more data, see `docs/api-notes.md`. If you train on the records, use the
  native transport.
- **For some models, the two transports do not give the model the same prompt
  for a request with tools.** The cause is the tool declaration, see above. We
  found this for `Qwen/Qwen3.5-4B`. A checkpoint that you trained on native
  records thus gets a different tool declaration through the `"openai"`
  transport. In the live test, such a checkpoint called the tool correctly
  through the two transports. If you can, record and use a checkpoint with the
  same transport.
- **The live tests ran with two models.** On 2026-12-21, the live tests passed
  with `Qwen/Qwen3.5-4B` and with `Qwen/Qwen4-35B-A3B`, on the two transports.
  No other model was tested on the live service. For the results, see "Live
  test results" in `docs/api-notes.md`.
- **Tinker does not sample from each model that it trains.** On 2026-12-21,
  `Qwen/Qwen3-8B` was trainable but not sampleable. Thus, an agent cannot use
  this model, and no model with the `qwen3` renderer is available for agents.
- **The native transport supports only the parts of the OpenAI API that agents
  use.**
  - It supports `n`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
    `stop`, and `timeout`.
  - It does not support streaming or `response_format`. `tool_choice` must be
    `"auto"`. A custom `stop` string works only with renderers that stop on
    strings. These unsupported options raise an error.
  - It ignores `extra_body` and the other request fields that it does not
    know, for example `frequency_penalty`. It logs a warning one time for each
    of these fields.
  - The renderer sets the chat template. To set thinking on or off, select a
    renderer with `renderer_name=`, for example `qwen3_disable_thinking`.
  - It does not parse a response that stopped at `max_tokens`. The full text
    of that response is in `content`, and `finish_reason` is `"length"`. For a
    thinking model, this text can be the reasoning, with or without the
    `<think>` tags. Thus, set `max_tokens` high enough for the reasoning and
    the answer.
- **camel-tinker supports only text.** For image content and audio content,
  the native transport raises `ConversionError`. `train` does not use a
  conversation that contains such content, and it logs a warning.
- **The offline tests prove the exact match with inference only for camel-ai
  0.2.90 and for the Qwen3, Qwen3.5, and Qwen3.8 renderers.** The live tests
  prove it for the Qwen4 renderer. For other versions and other renderers, read
  `plan.num_exact_examples` and `plan.num_prompt_mismatches` before you train.
- **Tools need a chat model with a renderer that supports tools.** Base models
  and Llama 3 cannot use tools. They use the `role_colon` and `llama3`
  renderers.
- **Each assistant turn is one example.** This gives the exact inference prompt
  for each turn. But the token cost increases with the square of the number of
  turns. A future version can pack turns for the renderers that permit it.
- **The CAMEL token counts are approximate.** CAMEL uses these counts to manage
  the context. With the native transport, the count uses the model tokenizer
  and a fixed number of tokens for each message. With the `"openai"` transport,
  CAMEL uses its tiktoken counter.
- **Training is synchronous.** `train` blocks until it is complete. It saves a
  checkpoint only at the end. Thus, you cannot continue a run that stopped
  before the end. To train a saved checkpoint further, see
  [Continue from a checkpoint](#continue-from-a-checkpoint).
- **The `"openai"` transport gives no parse data.** The checks for malformed
  responses apply only to the native transport.

## Development

1. Install the package with the development tools:

   ```bash
   pip install -e ".[dev]"
   ```

2. Run the checks:

   ```bash
   ruff check . && ruff format --check . && mypy && pytest
   ```

The unit tests and the integration tests do not use the network. Fake objects
replace the Tinker clients and the OpenAI client. A byte-level tokenizer with
the Qwen chat tokens operates the real tinker-cookbook renderers. CI runs the
same checks without secrets. In CI, the tests cannot connect to the network.

### Live tests

> **WARNING: The live tests call Tinker and cost money.**

The live tests run only if you give `--run-live` and set `TINKER_API_KEY`. Set
`TINKER_BASE_MODEL` to a chat model with tool support:

```bash
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B pytest tests/test_live.py --run-live -s
```

One run samples a small number of short responses. It trains one LoRA adapter
of rank 4 for two epochs. Then two runs of one epoch continue from this
adapter. Each run has a maximum of 20,000 training tokens. The checkpoints
expire after one hour.

On 2026-12-21, the ten live tests passed with `Qwen/Qwen3.5-4B` and with
`Qwen/Qwen4-35B-A3B`. The run with `Qwen/Qwen3.5-4B` made 16 sampling requests,
with approximately 3,950 prompt tokens and 1,060 response tokens. It used 6,676
training tokens. It took five minutes.

The test configuration removes the value of `TINKER_API_KEY` from the test
reports. With `-s`, pytest does not capture the output of a test. Thus, do not
print the key in a test.

## Report a problem

Report a problem at <https://github.com/muuki2/camel-tinker/issues>. Do not
put an API key or private trajectory data in a report. An error message from
Tinker can contain the name of your organization, and this name can be your
email address. Remove it before you put the message in a report. For changes
to the code, see [CONTRIBUTING.md](CONTRIBUTING.md). For a security problem,
see [SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
