# camel-tinker

Fine-tune [CAMEL-AI](https://github.com/camel-ai/camel) agents on their own
trajectories with [Tinker](https://tinker-docs.thinkingmachines.ai), Thinking
Machines' LoRA fine-tuning API.

camel-tinker does three things:

1. **Run** a CAMEL agent on a Tinker-hosted base model or LoRA checkpoint:
   `create_tinker_model(...)` returns a normal CAMEL model backend.
2. **Record** every request and response the agents make to JSONL, tagged by
   run and agent: `TrajectoryRecorder`.
3. **Train** on those records: `build_conversations(...)` turns them into one
   conversation per agent per run, and `train(...)` runs LoRA fine-tuning on
   Tinker and returns a checkpoint path that step 1 can load.

It is a general bridge: there is nothing specific to any one self-improvement
method, so it can sit under loops such as prompt optimization, rejection
sampling or self-distillation.

> **Cost warning.** Sampling and training on Tinker are billed per token, and
> nothing here is free once it reaches Tinker. Use small models while
> experimenting, set `max_tokens` on requests, run `train(..., dry_run=True)`
> first, and set `TrainConfig.max_train_tokens` to what you are willing to
> spend. The offline test suite never contacts Tinker.

## Install

Python 3.11 or newer (required by `tinker` and `tinker-cookbook`).

```bash
pip install "camel-tinker @ git+<repository-url>"   # or: pip install -e . from a checkout
pip install "mcp<2"
```

camel-ai 0.2.90, the latest stable release, fails to import with `mcp` 2.x
(`from camel.agents import ChatAgent` raises `ImportError`), so pin `mcp<2`
until camel-ai fixes it. `constraints.txt` holds the pins used for development:
`pip install -c constraints.txt -e ".[dev]"`.

Set your key in the environment; camel-tinker reads it from nowhere else and
never writes it to disk or logs:

```bash
export TINKER_API_KEY=...
```

## Quickstart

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


base_model = "Qwen/Qwen3.5-4B"  # a chat model whose renderer supports tools
recorder = TrajectoryRecorder("runs/trajectories.jsonl")
model = create_tinker_model(base_model, recorder=recorder, model_config_dict={"max_tokens": 1024})

for question in ["What is 17 + 25?", "What is 120 + 7?"]:
    recorder.new_run()  # one run per episode
    agent = ChatAgent(system_message="Use the add tool.", model=model, tools=[FunctionTool(add)])
    with recorder.tag(agent_id="calculator"):
        agent.step(question)

conversations = build_conversations(recorder.path)
config = TrainConfig(base_model=base_model, max_train_tokens=50_000, lora_rank=8)
print(train(conversations, config, dry_run=True).plan.summary())  # no Tinker calls

result = train(conversations, config)  # costs money
tuned = create_tinker_model(
    result.sampler_path, base_model=base_model, renderer_name=result.renderer_name
)
```

`examples/minimal_loop.py` is the same loop as a script:

```bash
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B python examples/minimal_loop.py           # sample + dry run
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B python examples/minimal_loop.py --train   # + train, reload, ask
```

## The two transports

`create_tinker_model(model, transport=...)` returns CAMEL's
`OpenAICompatibleModel` either way; only the client inside differs.

| | `"native"` (default) | `"openai"` |
| --- | --- | --- |
| How it reaches Tinker | Tinker SDK `SamplingClient` | Tinker's OpenAI-compatible endpoint (beta) |
| Who renders the chat | tinker-cookbook renderer, in your process | Tinker's server |
| Tool calls | parsed from the model's text by the renderer | returned by the endpoint as `tool_calls` |
| Records include sampled token ids | yes | no (the endpoint returns text) |
| Training data | exact: prompt rendered by the same code as inference, then the sampled tokens | re-rendered from text, so it can drift (see Limitations) |
| `model` | base model name or `tinker://` checkpoint | `tinker://` sampler checkpoint (base model names undocumented) |
| Streaming, `response_format`, forced `tool_choice` | not supported (raises) | as the endpoint supports |
| Extra downloads | the model's tokenizer, from Hugging Face | a tiktoken encoding, for CAMEL's default token counter (pass `token_counter=` to avoid) |

Use `"native"` when you will train on what you record. It renders prompts with
the same renderer `train` uses and keeps the exact sampled tokens, so training
shows the model what it saw and what it produced.
`tests/test_render_match.py` checks this token for token, for a conversation
with tool calls. The `"openai"` transport is useful for tools that only speak
OpenAI, and for comparing against the native path.

The endpoint URL defaults to
`https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`; override
it with `base_url=` or `TINKER_OPENAI_BASE_URL`.

## Recording

```python
recorder = TrajectoryRecorder("runs/t.jsonl", run_id="episode-1")
model = create_tinker_model(base_model, recorder=recorder)
```

Each call appends one JSON line with `run_id`, `agent_id`, `timestamp`,
`seq`, `transport`, `model`, `messages`, `tools`, `params`, the `response`
message (with `tool_calls` and `reasoning_content`), `finish_reason`, `usage`,
`latency_s`, `error`, and for the native transport `tinker.completion_token_ids`
with the renderer and base model.

Several agents usually share one model. To tell their calls apart, either:

- give each agent its own backend with a fixed id:
  `create_tinker_model(..., recorder=recorder, agent_id="critic")` (pass the
  same `sampling_client=` to avoid loading the model twice), or
- share one backend and tag the calls: `with recorder.tag(agent_id="critic"):
  critic.step(...)`.

A fixed `agent_id` wins over tags. Tags are context variables: they follow
asyncio tasks started inside the block, but a new thread starts untagged, so
tag inside the thread. `recorder.new_run()` starts a new default run id, and
`recorder.tag(run_id=...)` sets one for a block. Writes are locked per file, so
one recorder is safe across threads and asyncio tasks; give each process its
own file.

## Building a dataset

```python
def strip_hint(messages):
    for m in messages:
        if m["role"] == "system":
            m["content"] = m["content"].replace(HINT, "")
    return messages


conversations = build_conversations("runs/t.jsonl", transform=strip_hint)
```

- One conversation per agent per run, keeping tool calls and tool results.
  If an agent's history is reset or truncated within a run, or its tools
  change, each unbroken stretch becomes its own conversation (with a warning).
- CAMEL does not send an assistant's reasoning back to the model. The builder
  restores it from the recorded responses and attaches the sampled token ids.
- Assistant turns that no recorded response produced, such as text written
  into an agent's memory, are kept as context with `"trainable": False`.
  Responses cut off by `max_tokens` are not trained unless
  `include_truncated=True`.
- `transform` receives a deep copy of each conversation's messages and returns
  the messages to train on. Editing a turn that has sampled token ids makes the
  trainer re-render that turn from text, with a warning.
- `save_conversations` and `load_conversations` store conversations as JSONL.

## Training

```python
config = TrainConfig(
    base_model="Qwen/Qwen3.5-4B",  # the model the conversations were sampled from
    max_train_tokens=200_000,  # hard cap, see below
    lora_rank=32,
    learning_rate=1e-4,
    epochs=1,
    batch_size=8,
    validation_split=0.1,  # split by conversation
)
plan = train(conversations, config, dry_run=True).plan
print(plan.summary())
result = train(conversations, config)
result.sampler_path  # tinker://<run>/sampler_weights/<name>
```

- Each trainable assistant turn becomes one example: the prompt the model saw
  for that turn, then the turn, with loss on the turn's tokens only.
- The renderer is `config.renderer_name`, or else the one tinker-cookbook
  recommends for the base model. The native transport chooses its renderer the
  same way, so leave both at the default or set both to the same name.
- `max_train_tokens` caps all tokens sent to Tinker's training API in the run:
  forward-backward passes for every epoch plus validation forward passes.
  `train` raises `TokenBudgetExceeded` before creating a training client if
  the plan is over the cap, and checks again before each batch.
- `dry_run=True` builds every example and reports counts and planned tokens
  without calling Tinker (it loads the tokenizer, a free Hugging Face download).
- The checkpoint comes from `save_weights_for_sampler`; set
  `checkpoint_ttl_seconds` to let throwaway checkpoints expire.

## Limitations

- **Re-rendering can drift.** Data recorded over the `"openai"` transport has
  no token ids, so training re-renders it from text with the cookbook
  renderer. For Qwen3 thinking models, tinker-cookbook 0.8.2 renders one more
  newline before a tool call that follows reasoning than the Hugging Face
  template does (see `docs/api-notes.md`), so the fine-tune learns a format
  the model never produced. Record with the native transport if you will train.
- **Tool calls over the `"openai"` transport are unverified.** Tinker documents
  them, but nobody has run them through this package against the live service
  yet; `tests/test_live.py` checks it.
- **The native transport covers what agents need, not the whole OpenAI API.**
  No streaming, no `response_format` (structured output), `tool_choice` only
  `"auto"`, custom `stop` strings only with renderers that stop on strings.
  Unsupported options raise rather than being ignored.
- **Text only.** Image and audio content raise `ConversionError`.
- **Tools need a chat model whose renderer supports tools.** Base models and
  Llama 3 (`role_colon`, `llama3` renderers) cannot use tools.
- **One example per assistant turn** reproduces each inference prompt exactly,
  but long conversations cost O(turns²) tokens. Packing turns for renderers
  that allow it is future work.
- **Token counts for CAMEL's context management are approximate** (the model's
  tokenizer plus a fixed per-message overhead).
- **Synchronous training.** `train` blocks until done; there is no resume from
  a partial run.
- Only the first choice of an `n > 1` completion is recorded.

## Development

```bash
pip install -c constraints.txt -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

The unit and integration tests run offline. Fakes stand in for the Tinker
clients and the OpenAI client, and a byte-level tokenizer with Qwen's chat
tokens drives the real tinker-cookbook renderers. CI runs the same checks
without secrets.

Live tests call Tinker and cost money. They are skipped unless you pass
`--run-live` and set `TINKER_API_KEY`:

```bash
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B pytest tests/test_live.py --run-live -s
```

## License

Apache-2.0. See [LICENSE](LICENSE).
