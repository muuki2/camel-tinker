# Train

This page is a part of the [camel-tinker documentation](README.md).

`train` trains a LoRA adapter on Tinker with the conversations.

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
- `train` uses the renderer `config.renderer`. If you do not set it, `train`
  uses the default renderer of the base model. The native transport selects
  its renderer in the same way. Thus, use the default for both, or give the
  same renderer to both. `config.renderer` accepts a renderer of
  `tml_renderers.renderers` or a renderer config. See
  [The renderer](transports.md#the-renderer).
- `train` uses the sampled tokens of a turn only if the record has the same
  base model and the same renderer config as the run. If not, `train` renders
  the turn again from text and logs a warning.
- `max_train_tokens` is a hard limit on all tokens that the run sends to the
  Tinker training API. The limit includes the forward-backward passes of all
  epochs and the validation forward passes.
- If the plan is more than the limit, `train` raises `TokenBudgetExceeded`.
  This occurs before `train` creates a training client. `train` also examines
  the limit again before each batch.
- `dry_run=True` makes all examples and reports the counts and the planned
  tokens. It does not call Tinker, and it needs no download.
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
- To use the checkpoint, give the result to `create_tinker_model`:
  `create_tinker_model(result.sampler_path, base_model=result.base_model,
  renderer=result.renderer_config)`.
- If a Tinker call fails during training, `train` raises that error and saves
  no checkpoint. Tinker charges for the tokens that the run sent before the
  error.

## Continue from a checkpoint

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
