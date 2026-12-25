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

## Reasoning in the history

A model with reasoning writes its reasoning before each response. CAMEL
removes the reasoning of a turn when it sends the history to the model. Thus,
a CAMEL agent does not see its earlier reasoning.

With `send_reasoning=True`, the backend sends the reasoning back:

```python
model = create_tinker_model("Qwen/Qwen3.8-27B", send_reasoning=True, recorder=recorder)
```

- The backend remembers the reasoning of each response that it gave. When the
  turn comes back in a later request, the backend puts the reasoning into the
  turn again.
- The renderer then decides which reasoning stays in the prompt:

  | Renderer | Reasoning that stays in the prompt |
  | --- | --- |
  | `Qwen3`, `Qwen35` | The reasoning of the tool rounds that follow the last user message. |
  | `Qwen38`, `Qwen4`, `Qwen35(strip_thinking_from_history=False)` | All reasoning. |

- For the turns with reasoning that stays, the prompt of a turn starts with the
  prompt of the turn before it and with the tokens that the model sampled
  there. `tests/test_reasoning.py` examines this token by token, with a real
  CAMEL agent and the Qwen3, Qwen3.5, Qwen3.8, and Qwen4 renderers.
- The records have the reasoning in their messages. `build_conversations` sets
  `"reasoning_sent": True` on these turns, and `train` makes the same prompts.
- The default token counter of the backend counts the reasoning also. Thus,
  CAMEL keeps the context below its token limit. Your own `token_counter=`
  does not get the reasoning that the backend adds. With it, CAMEL counts
  fewer tokens than the request has.
- The requests have more prompt tokens, because they contain the reasoning.

The option changes the prompts that the model gets. The default is `False`,
which is the behavior of camel-tinker 0.3.

The backend identifies a turn by the conversation before it and by its text
and its tool calls. These rules apply:

- A turn gets its reasoning back only from the backend that made it. Use one
  backend for one agent.
- If CAMEL changes the history, the turns after the change get no reasoning.
  An example is a context summary. The conversation then continues without the
  earlier reasoning, and the records show this.
- A backend keeps the reasoning of 10,000 turns. Then it removes the turns
  that it did not use for the longest time.
- The `"openai"` transport does not accept the option. With it, the transport
  raises `ValueError`.

To use the clients without `create_tinker_model`, see
`camel_tinker.reasoning.ReasoningClient`.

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
