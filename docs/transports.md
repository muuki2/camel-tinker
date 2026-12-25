# Transports

This page is a part of the [camel-tinker documentation](README.md).

A transport is the method that the backend uses to connect to Tinker.

`create_tinker_model(model, transport=...)` always gives the CAMEL class
`OpenAICompatibleModel`. Only the client in the backend is different.

| | `"native"` (default) | `"openai"` |
| --- | --- | --- |
| Connection to Tinker | Tinker SDK `SamplingClient` | Tinker OpenAI-compatible endpoint (beta) |
| Chat template | `tml-renderers` renderer, in your process | Tinker server |
| Tool calls | The renderer parses the model text. | The endpoint returns `tool_calls`. |
| Sampled token IDs in the records | Yes | No. The endpoint returns only text. |
| Training data | Exact: the inference prompt, then the sampled tokens. | Rendered again from text. It can be different from inference. See [Limitations](limitations.md). |
| Value of `model` | Base model name or checkpoint path | Checkpoint path. In the live tests, the endpoint also accepted a base model name. The Tinker documentation does not describe this. |
| Streaming, `response_format`, forced `tool_choice` | Not supported. They raise an error. | Supported if the endpoint supports them. |
| Downloads | None. The renderer contains its tokenizer. | A tiktoken encoding for the default CAMEL token counter. To prevent this download, set `token_counter=`. |

Select the transport as follows:

- If you train on the records, use `"native"`. The native transport makes
  the prompt with the same renderer as `train`. It also keeps the exact sampled
  tokens. As a result, the training data is the same as the data that the model
  saw and wrote. `tests/test_render_match.py` examines this token by token, for
  a conversation with tool calls. The test uses the Qwen3, Qwen3.5, Qwen3.8,
  and Qwen4 renderers, with their real tokenizers.
- Use `"openai"` for tools that support only the OpenAI API. You can also use it
  to compare results with the native transport.

The default endpoint URL is
`https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`. To
change it, set `base_url=` or the environment variable `TINKER_OPENAI_BASE_URL`.

## The renderer

The native transport makes each prompt with a renderer of the `tml-renderers`
package. tinker-cookbook installs this package and uses it for its own chat
templates.

- If you give no renderer, the backend uses the default renderer of the base
  model.
- To use other settings, give a renderer as `renderer=`:

  ```python
  from tml_renderers import renderers

  model = create_tinker_model("Qwen/Qwen3.5-4B", renderer=renderers.Qwen35.disable_thinking())
  ```

- `renderer=` also accepts a renderer config. A renderer config is the dict
  that `renderer.to_config()` gives. Each record contains the config of its
  renderer, and `TrainResult.renderer_config` is such a dict.
- Use the same renderer for training (`TrainConfig.renderer`).
- If the base model has no default renderer, `create_tinker_model` raises
  `ValueError`. Then give a renderer. If you give a base model name or
  `base_model=`, the error comes before a call to Tinker. For a checkpoint path
  without `base_model=`, the backend first gets the base model from Tinker.
- The `"openai"` transport does not accept a renderer, because the Tinker
  server applies the chat template. With a renderer, it raises `ValueError`.

camel-tinker 0.2 selected a renderer with `renderer_name=`, for example
`"qwen3_5_disable_thinking"`. The renderers of `tml-renderers` have no names.
For the changes, see the [changelog](../CHANGELOG.md).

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
