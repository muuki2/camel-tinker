# Limitations

This page is a part of the [camel-tinker documentation](README.md).

Read this page before you use camel-tinker for important work.

- **Training data from the `"openai"` transport can be different from
  inference.** The endpoint returns only text. Thus, `train` renders these
  turns again with the tinker-cookbook renderer. We found two differences:
  - For Qwen3 thinking models, tinker-cookbook adds one newline more than the
    Hugging Face template. We found this in versions 0.8.2, 0.8.4, 0.8.5, and
    0.9.0. This newline comes before a tool call that follows reasoning. The
    trained model then learns a format that the model did not write.
  - For `Qwen/Qwen3.5-4B`, the endpoint and the tinker-cookbook renderer
    declare a tool differently. In the live test, the endpoint counted 9 more
    prompt tokens than the renderer for the same request with one tool. Thus,
    the training prompt is not the prompt that the endpoint used. For
    `Qwen/Qwen4-35B-A3B`, the two counts were equal.

  For more data, see [API notes](api-notes.md). If you train on the records, use the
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
  We tested no other model on the live service. For the results, see
  [Live test results](api-notes.md#live-test-results-2026-12-21).
- **camel-tinker does not operate with tinker-cookbook 0.10 or later.**
  camel-tinker uses the module `tinker_cookbook.renderers`. tinker-cookbook
  0.9 warns that version 0.10 removes this module. Thus, camel-tinker requires
  a tinker-cookbook version before 0.10. With tinker-cookbook 0.9, the import
  of camel-tinker gives a `DeprecationWarning`, and the results do not change.
  A later version of camel-tinker will use the renderers of the
  `tml-renderers` package.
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
  [Continue from a checkpoint](training.md#continue-from-a-checkpoint).
- **The `"openai"` transport gives no parse data.** The checks for malformed
  responses apply only to the native transport.
