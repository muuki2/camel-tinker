# Limitations

This page is a part of the [camel-tinker documentation](README.md).

Read this page before you use camel-tinker for important work.

- **Training data from the `"openai"` transport can be different from
  inference.** The endpoint returns only text, and the Tinker server makes the
  prompt. Thus, `train` renders these turns again with the renderer, and it has
  no data to compare the result with inference:
  - The records have no sampled token IDs and no prompt fingerprint. The plan
    thus counts none of these examples as exact.
  - In the offline tests, the renderers write a turn again as the model wrote
    it, token by token. The tests use the Qwen3, Qwen3.5, Qwen3.8, and Qwen4
    renderers. But the model can write a turn in a different form, for example
    with other spaces in the arguments of a tool call. The renderer writes one
    form only.
  - We cannot see the prompt of the server. We can only compare the number of
    prompt tokens. In the live tests of 2026-12-25, the endpoint and the
    renderer counted the same number for the same request with one tool. This
    was true for `Qwen/Qwen3.5-4B` (331 and 388 tokens for two requests) and
    for `Qwen/Qwen4-35B-A3B` (233 and 291 tokens). With version 0.2 and
    `Qwen/Qwen3.5-4B`, the endpoint counted 9 tokens more than the renderer.
    Equal counts do not prove equal prompts.

  For more data, see [API notes](api-notes.md). If you train on the records, use the
  native transport.
- **The live tests ran with two models.** On 2026-12-25, the live tests passed
  with `Qwen/Qwen3.5-4B` and with `Qwen/Qwen4-35B-A3B`, on the two transports.
  We tested no other model on the live service. For the results, see
  [Live test results](api-notes.md#live-test-results-2026-12-25).
- **Records and checkpoints of version 0.2 are not exact with version 0.3.**
  - A record of version 0.2 names its renderer, for example `qwen3_5`. Version
    0.3 does not know these names. Thus, `train` renders the turns of such a
    record again from text. It logs a warning for each turn, and the plan
    counts these examples as not exact. Record the runs again to get exact
    examples.
  - For `Qwen/Qwen3.5-4B`, the new renderer declares a tool in the OpenAI form:
    `{"type": "function", "function": {...}}`. The renderer of version 0.2
    wrote the function object only. Thus, a checkpoint that you trained with
    version 0.2 gets a different tool declaration from version 0.3.
  - For Qwen3 and Qwen3.5, the new renderer keeps the reasoning of the tool
    rounds that follow the last user message. The renderer of version 0.2
    removed it. This applies only if the caller sends the reasoning back.
    CAMEL does not send it back. Thus, this changes nothing for a CAMEL agent,
    if you do not set `send_reasoning=True`.
- **camel-tinker requires tinker-cookbook 0.9 or later, and it uses its new
  modules.** These modules are `tinker_cookbook.messages`,
  `tinker_cookbook.parsing`, and
  `tinker_cookbook.third_party.tml_renderers_compat`. They came with version
  0.9.0 or changed in it. A later version of tinker-cookbook can change them
  again. We could not test tinker-cookbook 0.10, because it was not released on
  2026-12-25. camel-tinker uses no name that tinker-cookbook 0.9.0 marks as
  deprecated. The tests make sure of this. camel-tinker 0.2 and earlier
  versions do not operate with tinker-cookbook 0.10.
- **The default renderer comes from `tml-renderers`.** If `tml-renderers` has
  no default renderer for a base model, `create_tinker_model` and `train`
  raise `ValueError`. Then give a renderer of `tml_renderers.renderers`.
  tinker-cookbook 0.8 had renderers for Llama 3 and for other base models.
  `tml-renderers` 0.5.3 does not have them.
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
  - The renderer sets the chat template. To set thinking on or off, give a
    renderer with `renderer=`, for example
    `tml_renderers.renderers.Qwen35.disable_thinking()`.
  - It does not parse a response that stopped at `max_tokens`. The full text
    of that response is in `content`, and `finish_reason` is `"length"`. For a
    thinking model, this text can be the reasoning, with or without the
    `<think>` tags. Thus, set `max_tokens` high enough for the reasoning and
    the answer.
- **For Qwen3.5 and Qwen3.8, a conversation can have only one system message,
  and it must be the first message.** The chat template of these models has
  this rule, and the `Qwen35` and `Qwen38` renderers apply it. For a different
  conversation, the native transport raises `ConversionError`, and `train` does
  not use the conversation. The Qwen3 and Qwen4 renderers do not have this
  rule.
- **A response that a stop sequence of the caller ended is not trained by
  default.** The model did not write its end token. Thus, the record has the
  termination `"malformed"`. Only a renderer that stops on strings accepts a
  stop sequence of the caller.
- **camel-tinker supports only text.** For image content and audio content,
  the native transport raises `ConversionError`. `train` does not use a
  conversation that contains such content, and it logs a warning.
- **The offline tests prove the exact match with inference only for camel-ai
  0.2.90 and for the Qwen3, Qwen3.5, Qwen3.8, and Qwen4 renderers.** For other
  versions and other renderers, read `plan.num_exact_examples` and
  `plan.num_prompt_mismatches` before you train.
- **Tools need a renderer that has a format for tool calls.** In
  `tml-renderers` 0.5.3, the renderers `DeepSeekV3`, `DeepSeekV31`, and
  `Inkling2RoleColon` have no such format. With tools, the native transport
  raises `ConversionError` for them.
- **A renderer that has thinking off does not render a turn with reasoning.**
  Such a renderer is, for example, `Qwen35.disable_thinking()`. If the records
  have reasoning and training uses this renderer, `train` does not use these
  conversations, and it logs a warning. Use the same renderer for inference
  and for training.
- **Each assistant turn is one example.** This gives the exact inference prompt
  for each turn. But the token cost increases with the square of the number of
  turns. A future version can pack turns for the renderers that permit it.
  With `send_reasoning=True`, the examples of the turns with reasoning permit
  it: each example starts with the example before it.
- **`send_reasoning` needs a history that CAMEL does not change.** If CAMEL
  changes the history, for example with a context summary, the turns after
  the change get no reasoning back. camel-ai 0.2.90 also changes the sequence
  of the history in the second step of an agent whose first step had two tool
  rounds (<https://github.com/camel-ai/camel/issues/4340>). Training stays
  exact in these cases, because the records have the messages as the model got
  them.
- **We tested `send_reasoning` only offline.** The offline tests use the real
  renderers and a real CAMEL agent. They do not show how a model behaves with
  its earlier reasoning in the prompt.
- **The CAMEL token counts are approximate.** CAMEL uses these counts to manage
  the context. With the native transport, the count uses the model tokenizer
  and a fixed number of tokens for each message. With the `"openai"` transport,
  CAMEL uses its tiktoken counter.
- **Training is synchronous.** `train` blocks until it is complete. It saves a
  checkpoint only at the end. Thus, you cannot continue a run that stopped
  before the end. To train a saved checkpoint further, see
  [Continue from a checkpoint](training.md#continue-from-a-checkpoint).
- **The `"openai"` transport gives no parse data.** The checks for malformed
  responses apply only to the native transport.
