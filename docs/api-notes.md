# API notes

What camel-tinker relies on in its dependencies, checked against the installed
source and the public docs on 2026-12-18. Re-check this file when upgrading any
of these packages.

## Versions checked

| Package | Version | Notes |
| --- | --- | --- |
| camel-ai | 0.2.90 | latest stable release on PyPI (0.2.91a7 is a pre-release) |
| tinker | 0.43.0 | installed by tinker-cookbook |
| tinker-cookbook | 0.8.2 | |
| tml-renderers | 0.5.2 | installed by tinker-cookbook |
| openai | 3.73.0 | |
| transformers | 5.27.1 | installed by tinker-cookbook |
| torch | 2.16.0 | installed by tinker-cookbook |
| mcp | 1.30.0 | pinned below 2 for development, see below |
| Python | 3.12.13 | tinker and tinker-cookbook require 3.11 or newer |

Sources: the installed packages under `site-packages`, and the documentation at
<https://tinker-docs.thinkingmachines.ai> and <https://docs.camel-ai.org>.

## Environment findings

- **Python 3.11 is the minimum.** `tinker` 0.43.0, `tinker-cookbook` 0.8.2 and
  `tml-renderers` 0.5.2 all declare `Requires-Python: >=3.11`, so this package
  cannot support 3.10.
- **camel-ai 0.2.90 fails to import with mcp 2.x.** `camel/toolkits/base.py`
  does `from mcp.server import FastMCP`; mcp 2.0 renamed it to
  `mcp.server.mcpserver.MCPServer`. camel-ai requires `mcp>=1.3.0` with no
  upper bound, so a fresh install picks mcp 2.3.0 and `from camel.agents import
  ChatAgent` raises `ImportError`. `constraints.txt` pins `mcp<2` for
  development and CI. It is not a package requirement yet.

## CAMEL (camel-ai 0.2.90)

`camel/models/model_factory.py`, `camel/models/openai_compatible_model.py`,
`camel/models/base_model.py`, `camel/agents/chat_agent.py`,
`camel/messages/func_message.py`.

- `ModelFactory.create(model_platform, model_type, model_config_dict=None,
  token_counter=None, api_key=None, url=None, timeout=None, max_retries=3,
  client=None, async_client=None, **kwargs)`. With
  `ModelPlatformType.OPENAI_COMPATIBLE_MODEL` and a string `model_type` it
  builds `OpenAICompatibleModel`. **Matches the assumption.**
- `client=` and `async_client=` replace the OpenAI clients CAMEL would build.
  CAMEL calls `client.chat.completions.create(messages=..., model=...,
  **model_config_dict, tools=...)`, `client.beta.chat.completions.parse(...)`
  for `response_format`, and `client.beta.chat.completions.stream(...)` for
  streamed structured output. `url` and `api_key` are then unused.
  **Matches the assumption.**
- `ChatAgent._get_model_response` raises `TypeError` unless the backend returns
  an `openai.types.chat.ChatCompletion`, so the native client builds that type.
- `ChatAgent._handle_batch_response` calls `json.loads` on every tool call's
  `arguments`. Malformed arguments would crash the agent, so the native
  transport never returns a call the renderer could not parse as a tool call.
- What CAMEL sends back as history differs from what the model returned.
  `reasoning_content` is dropped (`BaseMessage.to_openai_assistant_message`),
  `<think>` blocks are stripped (`BaseModelBackend.preprocess_messages`), tool
  arguments are re-serialized with `json.dumps(args, ensure_ascii=False)`, and
  tool results carry `tool_call_id` but no `name`.
- Without a `token_counter`, the backend uses `OpenAITokenCounter(GPT_4O_MINI)`,
  which loads a tiktoken encoding (downloaded on first use).
- An unknown model name (any Tinker model) gets `token_limit == 999_999_999`
  and a warning, logged each time the limit is read.
- camel-ai ships `py.typed`.

## Tinker SDK (tinker 0.43.0)

`tinker/lib/public_interfaces/{service_client,sampling_client,training_client,api_future}.py`,
`tinker/types/`, `tinker/lib/base_url.py`.

- `ServiceClient(user_metadata=None, project_id=None, *, display_name=None,
  base_url=None, api_key=None, ...)`. The API key falls back to the
  `TINKER_API_KEY` environment variable, then stored credentials. The default
  base URL is `https://tinker.thinkingmachines.dev/services/tinker-prod`.
- `create_lora_training_client(base_model, rank=32, seed=None, train_mlp=True,
  train_attn=True, train_unembed=True, user_metadata=None, optimizer=None)`
  returns a future; call `.result()`. **Matches the assumption.**
- `create_sampling_client(model_path=None, base_model=None, ...)` returns a
  future of a `SamplingClient`. `SamplingClient.get_base_model()` gives a
  checkpoint's base model.
- `TrainingClient.forward_backward(data, loss_fn, loss_fn_config=None)` and
  `forward(...)` return `APIFuture[ForwardBackwardOutput]`;
  `loss_fn_outputs[i]["logprobs"]` holds per-token log-probabilities.
  `optim_step(optim_params=None, *, adam_params=None)` takes
  `AdamParams(learning_rate, beta1, beta2, eps, weight_decay, grad_clip_norm)`.
  **Matches the assumption.**
- `save_state(name, ttl_seconds=None, ...)` saves a resumable training state.
  **Matches the assumption.**
- `save_weights_for_sampler(name, ttl_seconds=None, user_metadata=None)` returns
  a future whose result has `.path`, `tinker://<run>/sampler_weights/<name>`.
- **Correction:** `save_weights_and_get_sampling_client(name=None, ...,
  kind="snapshot")` returns a future of a `SamplingClient`, not a path, and its
  `name` argument is deprecated and ignored. The trainer uses
  `save_weights_for_sampler` to get a loadable path.
- `SamplingClient.sample(prompt: ModelInput, num_samples, sampling_params, ...)`
  returns `APIFuture[SampleResponse]`. `APIFuture` has both `.result()` and
  `__await__`. `sample_async` still exists but is deprecated in favour of
  `await sampling_client.sample(...)`. **Matches the assumption.**
- `SamplingParams(max_tokens=None, seed=None, stop=None, temperature=1,
  top_k=-1, top_p=1)`. `stop` accepts a string, a list of strings or a list of
  token ids, but not a mix. `max_tokens=None` means no explicit limit, so the
  native transport always sets one.
- `SampleResponse.sequences[i]` has `.tokens`, `.logprobs` and `.stop_reason`
  (`"length"` or `"stop"`).
- `Datum(model_input=ModelInput, loss_fn_inputs={"target_tokens", "weights"})`.
  The loss name is `"cross_entropy"`.

## Tinker OpenAI-compatible endpoint (beta)

- Base URL: `https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`,
  as given on <https://tinker-docs.thinkingmachines.ai/compatible-apis/openai>.
  It is the SDK's default base URL plus `/oai/api/v1`. The newer reference
  page (`/tinker/reference/openai/overview/`) shows only `<base URL>`, so
  camel-tinker lets `TINKER_OPENAI_BASE_URL` override it. **Matches the
  assumption, with that caveat.**
- Authentication: `Authorization: Bearer $TINKER_API_KEY`. **Matches.**
- `model` is a sampler checkpoint path; `GET /models` lists up to 20 of your
  models that have a sampler checkpoint. Whether plain base-model names are
  accepted is not documented. **Unverified.**
- Routes: `POST /chat/completions`, `POST /completions` and `GET /models`.
  **Matches.**
- **Correction:** tool calls are now documented. The chat-completions
  reference lists `tools`, `tool_choice` (`none`, `auto`, `required` or a named
  function), assistant `tool_calls` and tool `tool_call_id`, and refuses the
  `developer` and `function` roles. That they work end to end is **unverified**:
  it needs a key. `tests/test_live.py::test_openai_endpoint_passes_tool_calls_through`
  checks it.
- The chat template the server applies is not documented. The cookbook's Qwen3
  renderer says it matches the Hugging Face template, which the endpoint is
  said to use.

## tinker-cookbook (0.8.2)

`tinker_cookbook/renderers/{__init__,base,qwen3}.py`, `tinker_cookbook/model_info.py`,
`tinker_cookbook/tokenizer_utils.py`, `tinker_cookbook/supervised/{common,data}.py`,
`tinker_cookbook/recipes/sl_loop.py`, `tinker_cookbook/recipes/chat_sl/`.

- `renderers.get_renderer(name, tokenizer, image_processor=None,
  model_name=None)` and `model_info.get_recommended_renderer_name(model_name)`.
  Text-only recipes pass no image processor, even for VL-capable models.
- `tokenizer_utils.get_tokenizer(model_name)` loads the Hugging Face tokenizer
  (cached; Llama 3 is remapped to an ungated copy; Inkling uses tml-renderers).
- `Renderer.build_generation_prompt(messages, role="assistant", prefill=None)`
  returns a `ModelInput`.
- `build_supervised_example(messages, train_on_what)` returns
  `(ModelInput, weights)`. `build_supervised_examples(...)` splits a
  conversation into one example per assistant turn for renderers without the
  "extension property".
- `parse_response(tokens)` returns `(Message, ParseTermination)`;
  `ParseTermination` (`STOP_SEQUENCE`, `EOS`, `MALFORMED`) replaced an older
  boolean. Tool calls come back as `ToolCall` and unparseable ones as
  `UnparsedToolCall(raw_text, error)`.
- `get_stop_sequences()` returns `list[int]` or `list[str]`.
- `create_conversation_prefix_with_tools(tools, system_prompt)` merges tool
  specs into the system message. Renderers without a tool format
  (`role_colon`, `llama3`) raise `NotImplementedError`. Base (non-chat) models
  are mapped to `role_colon`, so they cannot use tools.
- `TrainOnWhat` has `LAST_ASSISTANT_MESSAGE`, `LAST_ASSISTANT_TURN`,
  `ALL_ASSISTANT_MESSAGES`, `ALL_MESSAGES`, `ALL_TOKENS`,
  `ALL_USER_AND_SYSTEM_MESSAGES` and `CUSTOMIZED`.
- `supervised.common.datum_from_model_input_weights(model_input, weights,
  max_length=None, reduction="none")` shifts to next-token targets; SFT recipes
  use `reduction="mean"`. `compute_mean_nll(logprobs, weights)` gives the loss.
- `recipes/sl_loop.py` is a flat loop: `forward_backward(batch,
  "cross_entropy")`, then `optim_step(AdamParams(lr, beta1=0.9, beta2=0.95,
  eps=1e-8))`, with linear learning-rate decay. camel-tinker follows the same
  pattern. **Matches the assumption.**

### Renderer drift found

For an assistant turn with reasoning, no text and a tool call, the Hugging Face
Qwen3 template (checked with `Qwen/Qwen3-8B` and
`transformers.apply_chat_template`) produces:

    <think>\nI should call add.\n</think>\n\n<tool_call>...

tinker-cookbook 0.8.2's `Qwen3Renderer.build_supervised_example` produces one
more newline:

    <think>\nI should call add.\n</think>\n\n\n<tool_call>...

Its `has_text` check counts the framed think block as text. Re-rendering such a
turn for training teaches a newline the model never produced. camel-tinker
avoids this by training on the token ids the native transport sampled. The
`openai` transport returns only text, so its data is re-rendered and is
affected. `tests/test_rendering.py` keeps an xfail test that turns into a pass
when upstream fixes it.

## Other references

- microsoft/agent-lightning: its `examples/` folder on `main` has no Tinker
  example; the README only links two blog posts about Tinker (not read). No
  code was taken from it. The README also links a vLLM post titled "No More
  Retokenization Drift", which names the problem that training on sampled
  token ids avoids here.
- SakanaAI/mass was not consulted.
