# Transports

This page is a part of the [camel-tinker documentation](README.md).

A transport is the method that the backend uses to connect to Tinker.

`create_tinker_model(model, transport=...)` always gives the CAMEL class
`OpenAICompatibleModel`. Only the client in the backend is different.

| | `"native"` (default) | `"openai"` |
| --- | --- | --- |
| Connection to Tinker | Tinker SDK `SamplingClient` | Tinker OpenAI-compatible endpoint (beta) |
| Chat template | tinker-cookbook renderer, in your process | Tinker server |
| Tool calls | The renderer parses the model text. | The endpoint returns `tool_calls`. |
| Sampled token IDs in the records | Yes | No. The endpoint returns only text. |
| Training data | Exact: the inference prompt, then the sampled tokens. | Rendered again from text. It can be different from inference. See [Limitations](limitations.md). |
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

## The API key

Put your Tinker API key in the environment variable `TINKER_API_KEY`. A Tinker
API key starts with `tml-`. The Tinker SDK refuses a value that does not have
this prefix.

The two transports get the key in different ways:

- The `"openai"` transport reads the key from this variable. It has no other
  source.
- For the native transport and for `train`, the Tinker SDK reads the key. The
  SDK uses this variable. If the variable is not set, the SDK uses the
  credentials that it stored.

camel-tinker does not write the key to a file or to a log.
