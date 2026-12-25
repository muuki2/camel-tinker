# API notes

This file lists the parts of the dependencies that camel-tinker uses. On
2026-12-18, we examined the installed source code and the public documentation.
On 2026-12-20, we examined the items again that have this date. If you upgrade
one of these packages, examine these items again.

On 2026-12-21, we ran the live tests on the Tinker service. For the results,
see [Live test results](#live-test-results-2026-12-21).

On 2026-12-25, we changed camel-tinker to the renderers of `tml-renderers`
(version 0.3.0), and we examined tinker-cookbook 0.9.0 and tml-renderers 0.5.3.
Then we ran the live tests again. For the results, see
[Live test results](#live-test-results-2026-12-25). The live tests of
2026-12-21 ran with version 0.2 and the renderers of tinker-cookbook 0.8.

Each item that comes from the original list of assumptions has one of these
labels:

- **Assumption: correct.** The source code agrees with the assumption.
- **Assumption: incorrect.** The source code does not agree. The item gives
  the correct data.
- **Verified on the live service.** The live tests of 2026-12-21 showed it.
  The live tests passed again on 2026-12-25, with version 0.3.

## Versions

| Package | Version | Notes |
| --- | --- | --- |
| camel-ai | 0.2.90 | The latest stable release on PyPI. 0.2.91a7 is a pre-release. |
| tinker | 0.43.0 | tinker-cookbook installs it. |
| tinker-cookbook | 0.9.0 | The first version that camel-tinker 0.3 accepts. |
| tml-renderers | 0.5.3 | tinker-cookbook 0.9.0 requires this version or later. |
| openai | 3.76.1 | |
| transformers | 5.27.1 | tinker-cookbook installs it. |
| torch | 2.16.0 | tinker-cookbook installs it. |
| mcp | 1.30.0 | Pinned below version 2. See [Environment](#environment). |
| Python | 3.12.13 and 3.11.12 | All tests pass on the two versions. CI also runs them on Python 3.13. |

These are the versions of a new installation on 2026-12-25. All offline tests
pass with them.

All offline tests also pass with the lowest versions that `pyproject.toml`
permits: camel-ai 0.2.90, tinker 0.43.0, tinker-cookbook 0.9.0, tml-renderers
0.5.3, openai 1.99.2, pydantic 2.10.6, torch 2.11.0, and mcp 1.3.0, on Python
3.11. A CI job tests these versions.

Versions 0.1 and 0.2 of camel-tinker used the renderers of tinker-cookbook
0.8.2 to 0.9.0 (`tinker_cookbook.renderers`). tinker-cookbook 0.9.0 gives a
`DeprecationWarning` for this module and for
`model_info.get_recommended_renderer_name`. It says that version 0.10.0 removes
them. The helper that gives the warning raises `RuntimeError` in its place when
the installed version is 0.10.0 or later. Thus, camel-tinker 0.2 and earlier
versions do not import with tinker-cookbook 0.10.

Sources:

- The installed packages in `site-packages`.
- <https://tinker-docs.thinkingmachines.ai>
- <https://docs.camel-ai.org>

## Environment

- **Python 3.11 is the minimum version.** `tinker` 0.43.0, `tinker-cookbook`
  0.9.0, and `tml-renderers` 0.5.3 declare `Requires-Python: >=3.11`. Thus,
  camel-tinker cannot support Python 3.10.
- **camel-ai 0.2.90 does not import with mcp 2.x.**
  - `camel/toolkits/base.py` contains `from mcp.server import FastMCP`.
  - mcp 2.0 changed this name to `mcp.server.mcpserver.MCPServer`.
  - camel-ai requires `mcp>=1.3.0` and gives no upper limit. Thus, without a
    limit, a new installation gets mcp 2.x (2.4.0 on 2026-12-20).
  - With mcp 2.x, `from camel.agents import ChatAgent` raises `ImportError`.
    We reproduced this in a new environment on 2026-12-20.
  - Thus, the requirements of camel-tinker contain `mcp<2`. Remove this limit
    when camel-ai supports mcp 2.x.
  - On 2026-12-21, the `master` branch of camel-ai and the pre-release
    0.2.91a7 declare `mcp>=1.3.0,<2`. Thus, the next stable release of camel-ai
    has this limit itself. The camel-ai report is
    <https://github.com/camel-ai/camel/issues/4506>.
- **camel-ai 0.2.90 does not import with openai below 1.99.2.**
  - camel-ai declares `openai>=1.86.0`.
  - `camel/types/openai_types.py` imports
    `ChatCompletionMessageFunctionToolCall`. openai has this name only from
    version 1.99.2.
  - Thus, the requirements of camel-tinker contain `openai>=1.99.2`.
  - On 2026-12-21, the `master` branch of camel-ai declares
    `openai>=1.86.0,<3`. The lower limit is thus still incorrect. camel-ai
    0.2.90 has no upper limit, and all tests pass with openai 3.74.1.
- **tml-renderers 0.5.3 does not import with torch 2.10.**
  - tinker-cookbook 0.9.0 declares `torch>=2.10`. tml-renderers declares no
    requirements.
  - With torch 2.10.0, `import tml_renderers` raises `ImportError`:
    `tml_renderers requires PyTorch >= 2.11 with its stable ABI`. A CI job
    showed this on 2026-12-25.
  - Thus, the requirements of camel-tinker contain `torch>=2.11`.
- **Direct imports.** camel-tinker imports `tinker`, `torch`, `pydantic`, and
  `tml_renderers`. The requirements name them, although tinker-cookbook and
  openai install them too.
- **psutil on Linux for ARM.** camel-ai requires psutil. On 2026-12-25, an
  installation in a `python:3.12-slim` container for `linux/arm64` built
  psutil 5.9.8 from source. This needs a C compiler. Thus, the `Dockerfile`
  installs `gcc`.

## CAMEL (camel-ai 0.2.90)

Files:

- `camel/models/`: `model_factory.py`, `openai_compatible_model.py`, and
  `base_model.py`.
- `camel/agents/chat_agent.py`.
- `camel/messages/func_message.py`.

- **`ModelFactory.create`.** **Assumption: correct.**
  - Signature: `create(model_platform, model_type, model_config_dict=None,
    token_counter=None, api_key=None, url=None, timeout=None, max_retries=3,
    client=None, async_client=None, **kwargs)`.
  - With `ModelPlatformType.OPENAI_COMPATIBLE_MODEL` and a string
    `model_type`, it makes an `OpenAICompatibleModel`.
- **`client=` and `async_client=`.** **Assumption: correct.**
  - These objects replace the OpenAI clients that CAMEL makes.
  - CAMEL calls `client.chat.completions.create(messages=..., model=...,
    **model_config_dict, tools=...)`.
  - For `response_format`, CAMEL calls `client.beta.chat.completions.parse`.
  - For streamed structured output, CAMEL calls
    `client.beta.chat.completions.stream`.
  - If you give a client, CAMEL does not use `url` or `api_key`.
- **Response type.** `ChatAgent._get_model_response` raises `TypeError` if the
  response is not an `openai.types.chat.ChatCompletion`. Thus, the native
  client makes this type.
- **Tool arguments.** `ChatAgent._handle_batch_response` calls `json.loads` on
  the `arguments` of each tool call. Malformed arguments stop the agent with an
  error. Thus, the native transport does not return a call as a tool call if
  the renderer cannot parse it.
- **History that CAMEL sends back to the model.** It is different from the
  response of the model:
  - CAMEL removes `reasoning_content`
    (`BaseMessage.to_openai_assistant_message`).
  - CAMEL removes `<think>` blocks (`BaseModelBackend.preprocess_messages`).
    It does this if `extract_thinking_from_response` is true, which is the
    default.
  - CAMEL writes the tool arguments again with
    `json.dumps(args, ensure_ascii=False)`.
  - Tool results have `tool_call_id` but no `name`.
- **Order of the history after tool rounds.** We found this on 2026-12-20.
  - `BaseModelBackend.preprocess_messages` puts each assistant message that has
    tool calls together with its tool results.
  - It releases only one of these groups before each message that has no tool
    calls.
  - Thus, after a step with two tool rounds, the next step sends this order:
    tool round 1, the final answer, tool round 2, the new user message.
  - In the step that makes the tool calls, the order is correct.
  - The model gets the changed order at inference. camel-tinker records this
    order, and `train` uses it.
  - This request does not continue the previous request. Thus,
    `build_conversations` starts a new conversation there.
  - `tests/test_render_match.py` contains an xfail test for this order. When
    camel-ai corrects the order, this test passes.
  - camel-ai has a report for this problem:
    <https://github.com/camel-ai/camel/issues/4340>. A correction is in
    pull request 4342. On 2026-12-21, the two were open, and the `master`
    branch had the problem.
- **Timeout.** `OpenAICompatibleModel` uses `timeout`, or the `MODEL_TIMEOUT`
  environment variable, or 180 seconds. It applies this value only to a client
  that it makes itself. For the `"openai"` transport, camel-tinker makes the
  client and applies the same rule. For the native transport, camel-tinker
  gives `timeout` to `APIFuture.result`. Without `timeout`, the native
  transport sets no limit.
- **Token counter.** If you do not give a `token_counter`, the backend uses
  `OpenAITokenCounter(GPT_4O_MINI)`. This counter downloads a tiktoken encoding
  at its first use.
- **Token limit.** For an unknown model name, `token_limit` is `999_999_999`.
  All Tinker model names are unknown to CAMEL. CAMEL logs a warning each time
  it reads the limit.
- **Type data.** camel-ai includes a `py.typed` file.

## Tinker SDK (tinker 0.43.0)

Files:

- `tinker/lib/public_interfaces/`: `service_client.py`, `sampling_client.py`,
  `training_client.py`, and `api_future.py`.
- `tinker/types/`.
- `tinker/lib/base_url.py`.

- **`ServiceClient`.**
  - Signature: `ServiceClient(user_metadata=None, project_id=None, *,
    display_name=None, base_url=None, api_key=None, ...)`.
  - If you do not give `api_key`, it reads the `TINKER_API_KEY` environment
    variable. If that variable is not set, it uses the stored credentials
    (`~/.tinker/credentials.json`).
  - camel-tinker gives no `api_key` to the SDK. Thus, this rule applies to the
    native transport and to `train`. Only the `"openai"` transport reads the
    variable itself, and it has no other source.
  - **Verified on the live service.** The SDK accepts a key that starts with
    `tml-`, or a JWT. For a different value, `ServiceClient()` raises
    `TinkerError` and sends no request. For a key that Tinker refuses, the
    first call raises `AuthenticationError` with HTTP status 401.
  - The default base URL is
    `https://tinker.thinkingmachines.dev/services/tinker-prod`.
- **`create_lora_training_client`.** **Assumption: correct.**
  - Signature: `create_lora_training_client(base_model, rank=32, seed=None,
    train_mlp=True, train_attn=True, train_unembed=True, user_metadata=None,
    optimizer=None)`.
  - It returns a future. Call `.result()` to get the client.
- **`create_sampling_client`.**
  - Signature: `create_sampling_client(model_path=None, base_model=None, ...)`.
  - It returns a future of a `SamplingClient`.
  - `SamplingClient.get_base_model()` gives the base model of a checkpoint.
- **`forward_backward`, `forward`, and `optim_step`.** **Assumption:
  correct.** **Verified on the live service.**
  - `forward_backward(data, loss_fn, loss_fn_config=None)` and `forward(...)`
    return `APIFuture[ForwardBackwardOutput]`.
  - `loss_fn_outputs[i]["logprobs"]` contains the log-probability of each
    token.
  - `optim_step(optim_params=None, *, adam_params=None)` takes
    `AdamParams(learning_rate, beta1, beta2, eps, weight_decay, grad_clip_norm)`.
- **`save_state`.** **Assumption: correct.** **Verified on the live service.**
  - `save_state(name, ttl_seconds=None, overwrite=False, user_metadata=None)`
    saves a training state that you can continue later.
  - The result has `.path`, in the format `tinker://<run>/weights/<name>`.
  - The state and the sampler checkpoint of one run can have the same name.
  - `train` calls it only if `TrainConfig.save_state` is true.
- **`create_training_client_from_state`.** **Verified on the live service.**
  - Signature: `create_training_client_from_state(path, base_model=None,
    user_metadata=None, optimizer=None)`. It returns a future of a training
    client that has the weights at `path`.
  - It does not restore the optimizer state.
    `create_training_client_from_state_with_optimizer` restores it.
    camel-tinker does not use that function.
  - The SDK documentation gives a state path (`.../weights/<name>`) as `path`.
    On the live service, Tinker also accepted a sampler checkpoint path
    (`.../sampler_weights/<name>`). The first loss of the two continued runs
    was the same number. Tinker can change this, because the documentation
    does not promise it.
  - `TrainingClient.get_info()` gives the base model of the checkpoint
    (`model_data.model_name`) and its LoRA rank (`lora_rank`). The two fields
    are optional in the SDK. On the live service, they had values.
  - `train` uses this function for `TrainConfig.resume_from`.
- **The list of models.** We examined it on 2026-12-21.
  - `RestClient().get_server_capabilities().result().supported_models` gives
    each model with `sampleable`, `trainable`, and `max_context_length`.
  - `Qwen/Qwen3-8B` was trainable but not sampleable. No other Qwen3 model was
    in the list. Thus, Tinker does not sample from a model with the `qwen3`
    renderer.
  - A request to sample from such a model fails with HTTP status 400 and the
    message `Sampling is not supported for <model>`.
  - An error message from Tinker can contain the name of your organization.
    This name can be your email address.
- **`save_weights_for_sampler`.**
  - Signature: `save_weights_for_sampler(name, ttl_seconds=None,
    user_metadata=None)`.
  - It returns a future. The result has `.path`, in the format
    `tinker://<run>/sampler_weights/<name>`. On the live service, `<run>` had
    the form `<session ID>:train:0`.
  - The SDK documentation says that `ttl_seconds` must be between 3600 (one
    hour) and 10 years. `TrainConfig` refuses a smaller value, because Tinker
    would refuse it only after the training run.
  - **Verified on the live service.** Tinker accepts `ttl_seconds=3600`.
- **`save_weights_and_get_sampling_client`.** **Assumption: incorrect.**
  - It returns a future of a `SamplingClient`. It does not return a path.
  - The SDK marks its `name` argument as deprecated, and the function ignores
    it.
  - Thus, the trainer uses `save_weights_for_sampler` to get a path that
    `create_tinker_model` can load.
- **`SamplingClient.sample`.** **Assumption: correct.**
  - Signature: `sample(prompt: ModelInput, num_samples, sampling_params, ...)`.
  - It returns `APIFuture[SampleResponse]`. `APIFuture` has
    `.result(timeout=None)` and `__await__`.
  - The SDK marks `sample_async` as deprecated. Use
    `await sampling_client.sample(...)`.
  - **Verified on the live service.** The synchronous call and the
    asynchronous call work, also with a time limit. `top_k` and
    `num_samples=2` work. Each complete response ended with the stop token of
    the renderer.
- **`SamplingParams`.**
  - Fields: `max_tokens=None`, `seed=None`, `stop=None`, `temperature=1`,
    `top_k=-1`, `top_p=1`.
  - `stop` accepts a string, a list of strings, or a list of token IDs. It
    does not accept a mixed list.
  - `max_tokens=None` gives no explicit limit. Thus, the native transport
    always sets a limit.
  - `top_k=-1` sets no top-k limit. The native transport sends `top_k` only
    if the request has it.
- **`SampleResponse`.** Each item in `sequences` has `.tokens`, `.logprobs`,
  and `.stop_reason`. The value of `stop_reason` is `"length"` or `"stop"`.
- **`Datum`.** `Datum(model_input=ModelInput, loss_fn_inputs={"target_tokens",
  "weights"})`. The name of the loss function is `"cross_entropy"`.

## Tinker OpenAI-compatible endpoint (beta)

- **Base URL.** **Assumption: correct, with one limit.**
  - The URL is
    `https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`.
  - Source: <https://tinker-docs.thinkingmachines.ai/compatible-apis/openai>.
  - The URL is the default base URL of the SDK, plus `/oai/api/v1`.
  - The newer reference page (`/tinker/reference/openai/overview/`) shows only
    `<base URL>`. Thus, `TINKER_OPENAI_BASE_URL` can replace the default.
- **Authentication.** **Assumption: correct.** The header is
  `Authorization: Bearer $TINKER_API_KEY`.
- **Model name.** **Verified on the live service.** The value of `model` is a
  sampler checkpoint path. `GET /models` lists a maximum of 20 of your models
  that have a sampler checkpoint.
- **Base model names as `model`.** **Verified on the live service.** The
  documentation does not say if the endpoint accepts them. On 2026-12-21, the
  endpoint accepted `Qwen/Qwen3.5-4B`. Tinker can change this, because the
  documentation does not promise it.
- **Routes.** **Assumption: correct.** The endpoint has
  `POST /chat/completions`, `POST /completions`, and `GET /models`.
- **Tool calls in the documentation.** **Assumption: incorrect.** The
  documentation now describes tool calls:
  - Request fields: `tools` and `tool_choice`. The values of `tool_choice` are
    `none`, `auto`, `required`, or a named function.
  - Assistant messages have `tool_calls`. Tool messages have `tool_call_id`.
  - The endpoint refuses the `developer` and `function` roles.
- **Tool calls on the live service.** **Verified on the live service.** The
  test `tests/test_live.py::test_openai_endpoint_passes_tool_calls_through`
  examines this.
  - With `tool_choice="required"`, the endpoint returned `tool_calls`.
  - The ID of a tool call had the form `functions.add:0`.
  - The message had `content: null`. The reasoning was in a
    `reasoning_content` field.
  - A CAMEL agent on the `"openai"` transport completed a step with a tool:
    one response with a tool call, then one response with the answer.
- **A response that stops at `max_tokens`.** **Verified on the live service.**
  For a response that stopped in the reasoning, the endpoint returned
  `content: null` and put the text in `reasoning_content`. The native transport
  puts this text in `content`, because the parser reads only a response that
  has the end token.
- **Chat template.** The documentation does not identify the chat template of
  the server. On the live service, with camel-tinker 0.2 and `Qwen/Qwen3.5-4B`,
  the endpoint did not count the same number of prompt tokens as the renderer
  of tinker-cookbook 0.8. See
  [Tool declaration difference](#tool-declaration-difference).

## tinker-cookbook (0.9.0) and tml-renderers (0.5.3)

We examined these packages on 2026-12-25. Only
`src/camel_tinker/rendering.py` and `src/camel_tinker/trainer.py` import them.

Files:

- `tml_renderers/`: `renderer.py`, `renderers.pyi`, `model_info.py`,
  `tinker.py`, `tokenizers.pyi`, and `parse_errors.pyi`.
- `tinker_cookbook/`: `messages.py`, `parsing.py`, `model_info.py`, and
  `third_party/tml_renderers_compat.py`.
- `tinker_cookbook/supervised/`: `common.py` and `data.py`.

- **The renderers.** `tml_renderers.renderers` has one class for each model
  family, for example `Qwen3`, `Qwen35`, `Qwen38`, and `Qwen4`.
  - The arguments of the constructor are the settings, for example
    `Qwen35(strip_thinking_from_history=True, enable_thinking=True)`.
  - Class methods make usual variants, for example
    `Qwen35.disable_thinking()`.
  - A renderer contains its tokenizer (`renderer.tokenizer`). The tokenizer
    data is in the package. Thus, a renderer needs no download.
  - The first renderer of a family takes approximately 0.1 seconds to make.
- **Renderer selection.**
  - `tinker_cookbook.model_info.get_default_renderer(model_name)` gives the
    default renderer of a model. It calls
    `tml_renderers.get_default_renderer`.
  - The registry is `tml_renderers.model_info.MODEL_RENDERERS`. A model that
    is not in it raises `ValueError`.
  - The registry has the Qwen, DeepSeek, Kimi, GLM, Nemotron, gpt-oss, and
    Inkling models. It has no Llama model.
- **Renderer config.**
  - `renderer.to_config()` gives a dict with the class name (`renderer`), each
    constructor argument, and `config_version`.
  - `tml_renderers.renderers.from_config(config)` makes the renderer again.
  - camel-tinker records this dict, and it compares two renderers with it.
- **The prompt.**
  - `renderer.render_for_completion(messages)` returns `(spans, parser)`.
  - `tml_renderers.tinker.token_spans_to_tinker_model_input(spans)` changes
    the spans into a `ModelInput`.
  - The parser reads the response to this prompt.
- **Messages.**
  - `tinker_cookbook.messages` has `Message`, `ToolCall`, `ToolSpec`, and
    `TrainOnWhat`.
  - `tml_renderers_compat.tinker_messages_to_message_list(messages)` changes
    these messages into the type that the renderers take.
  - The conversion writes the arguments of a tool call again, with the spaces
    of `json.dumps`. Arguments that are not a JSON object raise `ValueError`.
- **Tools in the prompt.**
  - `tml_renderers_compat.conversation_prefix_with_tools(tools, system_prompt)`
    gives a `tool_declare` message, then the system message.
  - The renderer writes the declaration in the format of its model. The Qwen
    renderers write each tool as the full object: `{"type": "function",
    "function": {...}}`.
  - The renderers `DeepSeekV3`, `DeepSeekV31`, and `Inkling2RoleColon` raise
    `ValueError` for a `tool_declare` message.
- **Qwen formats.**
  - `Qwen3` writes a tool call as JSON in `<tool_call>` tags. Its prompt ends
    with `<|im_start|>assistant\n`.
  - `Qwen35`, `Qwen38`, and `Qwen4` write a tool call as XML:
    `<function=name>` and `<parameter=name>`.
  - The prompt of `Qwen35` and `Qwen38` ends with `<think>\n`. Thus, the
    sampled tokens start in the think block.
  - The prompt of `Qwen4` ends with `<think>`, with no newline. The model
    writes `</think>` with no newlines also. `Qwen4` adds the line
    `Reasoning effort is set to high.` to the system message.
- **Reasoning in the history.** We examined a request with reasoning in two
  assistant turns: a turn before the last user message, and a tool round after
  it.
  - `Qwen3` and `Qwen35` remove the reasoning of the first turn and keep the
    reasoning of the tool round.
  - `Qwen35(strip_thinking_from_history=False)`, `Qwen38`, and `Qwen4` keep
    the two.
  - CAMEL does not send reasoning back. Thus, a CAMEL agent has no reasoning
    in its requests, if the backend does not put it back
    (`send_reasoning=True`).
  - With the reasoning in the request, the prompt of a tool round starts with
    the prompt of the turn before it and with the tokens that the model
    sampled there. This applies to the four renderers. `Qwen38` and `Qwen4`
    keep this property after a new user message. `Qwen3` and `Qwen35` do not,
    because they remove the earlier reasoning there.
  - CAMEL counts the context of an agent with
    `token_counter.count_tokens_from_messages(messages)` on the full list of
    messages (`ScoreBasedContextCreator.create_context`). Thus, the counter of
    the backend can count the reasoning that the backend adds.
- **Stop sequences.** `renderer.stop()` returns token IDs, strings, one
  string, or `None`. All renderers of version 0.5.3 return token IDs, apart
  from `Inkling2RoleColon`. That renderer returns the string `"\n\nUser:"`.
- **Parsing.**
  - `tinker_cookbook.parsing.parse_reply(parser, tokens)` returns the
    assistant message. It raises `ValueError` if the response has no end token
    or does not parse.
  - `finished_parts(renderer, tokens, error)` returns the parts that did parse
    for a response that has its end token. A tool call that does not parse is
    an `UnparsedToolCall(raw_text, error)`.
  - The parser gives each tool call an ID of the form `functions.add:0`. The
    number is the position of the call in the response. Thus, the same ID can
    occur in two responses of one conversation. camel-tinker gives a new ID to
    a call if the conversation has its ID already.
- **Supervised examples.**
  - `tml_renderers_compat.tinker_messages_to_sft_message_list(messages,
    train_on_what)` sets the loss weights.
  - `renderer.render_for_sft(messages)` returns the training examples.
  - `tml_renderers.tinker.training_example_to_tinker_model_input_and_weights`
    changes one example into `(ModelInput, weights)`.
  - A renderer that has thinking off raises `ValueError` for a trained turn
    that has reasoning.
- **Datums and loss.**
  - `supervised.common.datum_from_model_input_weights(model_input, weights,
    max_length=None, reduction="none")` moves the targets by one token for
    next-token prediction.
  - The supervised recipes use `reduction="mean"`.
  - `compute_mean_nll(logprobs, weights)` calculates the loss.
- **`recipes/sl_loop.py`.** **Assumption: correct.** We examined it in
  tinker-cookbook 0.8.2.
  - The loop calls `forward_backward(batch, "cross_entropy")`.
  - Then it calls `optim_step(AdamParams(lr, beta1=0.9, beta2=0.95,
    eps=1e-8))`.
  - The learning rate decreases linearly.
  - camel-tinker uses the same pattern.

### Comparison of the old and the new renderers

On 2026-12-25, we rendered the same conversation with the renderer of
tinker-cookbook 0.9.0 (`tinker_cookbook.renderers`, as version 0.2 used it)
and with the renderer of tml-renderers 0.5.3. The conversation had a system
message, one tool, a question, a tool call with reasoning, the tool result,
and an answer.

| Model | Prompt for the first turn | Example for the last turn |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | The same tokens (192) | The same tokens (253) and the same weights |
| `Qwen/Qwen3.5-4B` | 281 tokens and 290 tokens | 340 tokens and 359 tokens |
| `Qwen/Qwen3-8B` | The same tokens (168) | 218 tokens and 227 tokens |

The differences have two causes:

- **The tool declaration.** For Qwen3.5, the old renderer wrote the function
  object only. The new renderer writes the full object. This is 9 tokens more
  for this tool.
- **Reasoning in the history.** The new Qwen3 and Qwen3.5 renderers keep the
  reasoning of the tool round. The old renderers removed it. The example for
  the last turn had this reasoning in its history, because the comparison did
  not remove it. camel-tinker removes it for a CAMEL agent, as CAMEL does.

### Renderer difference in tinker-cookbook 0.8

Versions 0.1 and 0.2 of camel-tinker had this difference. It occurred for an
assistant turn that has reasoning, no text, and a tool call.

The Hugging Face Qwen3 template gives this text. We examined it with
`Qwen/Qwen3-8B` and `transformers.apply_chat_template`.

    <think>\nI should call add.\n</think>\n\n<tool_call>...

`Qwen3Renderer.build_supervised_example` in tinker-cookbook 0.8.2, 0.8.4,
0.8.5, and 0.9.0 gives one newline more:

    <think>\nI should call add.\n</think>\n\n\n<tool_call>...

The cause: its `has_text` check counts the think block as text. The report is
<https://github.com/thinking-machines-lab/tinker-cookbook/issues/1079>.

The `Qwen3` renderer of tml-renderers 0.5.3 does not have this difference. It
gives the text of the template. Thus, camel-tinker 0.3 does not have it. The
test `test_qwen3_rerender_matches_hf_template_for_thinking_then_tool_call` in
`tests/test_rendering.py` examines this. The test was an xfail test in version
0.2.

### Tool declaration difference

We found this difference on 2026-12-21, with camel-tinker 0.2,
`Qwen/Qwen3.5-4B`, and one tool. camel-tinker 0.3 uses a different renderer.
See the end of this section.

The Qwen3 and Qwen3.5 renderers of tinker-cookbook 0.8 write each tool into
the system message as the function object only:

    {"name": "add", "description": "...", "parameters": {...}}

The Hugging Face template writes each tool as the caller gives it. For a tool
in the OpenAI format, this is the full object:

    {"type": "function", "function": {"name": "add", "description": "...", "strict": true, "parameters": {...}}}

We counted the prompt tokens of two requests from the live tests:

| Request | tinker-cookbook `qwen3_5` | Tinker OpenAI-compatible endpoint | Hugging Face template, full object | Hugging Face template, full object without `strict` | Hugging Face template, function object only |
| --- | --- | --- | --- | --- | --- |
| System message, question, one tool | 322 | 331 | 336 | 331 | 322 |
| The same, plus the tool call and the tool result | 379 | 388 | 393 | 388 | 379 |

What the table shows:

- With the function object only, the Hugging Face template gives the same text
  as the `qwen3_5` renderer, for the two requests.
- The counts of the endpoint agree with the full object without the `strict`
  field. We did not see the prompt of the server. Thus, this is a conclusion
  from the counts.

The effect:

- The native transport is not affected. Inference and training use the same
  renderer, and the plan compares the two prompts.
- For records from the `openai` transport, training does not make the prompt
  that the server used. The two prompts declare the tool differently.
- A checkpoint from native records gets a different tool declaration when you
  use it through the `openai` transport. In the live test, such a checkpoint
  called the tool correctly through that transport.

`Qwen/Qwen4-35B-A3B` does not have this difference. Its renderer writes the
full object. For the same two requests, the renderer and the endpoint counted
the same number of prompt tokens: 233 and 285.

**Version 0.3.** The `Qwen35` renderer of tml-renderers writes the full object
without the `strict` field. In the table, this is the form that agrees with
the counts of the endpoint. In the live tests of 2026-12-25, the renderer and
the endpoint counted the same number of prompt tokens for `Qwen/Qwen3.5-4B`:
331 and 331 for the first request, and 388 and 388 for the second request.
These are the counts of the endpoint in the table. We did not see the prompt
of the server. Thus, this is a conclusion from the counts.

## Live test results (2026-12-25)

These results are for camel-tinker 0.3.0, with the renderers of tml-renderers
0.5.3.

We ran `tests/test_live.py` with two models, on Python 3.12, with camel-ai
0.2.90, tinker 0.43.0, tinker-cookbook 0.9.0, tml-renderers 0.5.3, and openai
3.73.0. The ten tests passed with each model.

| | `Qwen/Qwen3.5-4B` | `Qwen/Qwen4-35B-A3B` |
| --- | --- | --- |
| Renderer | `Qwen35`, default settings | `Qwen4`, default settings |
| Result | 10 passed in 277 seconds | 10 passed in 363 seconds |
| Examples that are exact | All | All |
| Sampling requests | 16 | 16 |
| Recorded requests | 11 | 11 |
| Prompt tokens of the recorded requests | 3,606 | 2,625 |
| Response tokens of the recorded requests | 792 | 509 |
| Training tokens of the first run | 3,452 | 2,518 |
| Training tokens of each of the two continued runs | 851 | 668 |
| Loss of the base model for the first example | 0.256 | 0.974 |
| Loss for the same example at the start of a continued run | 0.024 | 0.557 |
| Prompt tokens for the first request, endpoint and renderer | 331 and 331 | 233 and 233 |
| Prompt tokens for the second request, endpoint and renderer | 388 and 388 | 291 and 291 |

What the runs showed, for the two models:

- **The training prompts were the prompts that Tinker sampled from.** The plan
  reported `num_exact_examples` equal to the number of examples and
  `num_prompt_mismatches` equal to 0. This was true for each of the three
  native runs: 2 of 2 examples, 2 of 2 examples, and 4 of 4 examples.
- **The end token.** Each recorded response of the native transport that the
  token limit did not stop ended with the end token. The termination was
  `stop_sequence` for each of them.
- **Tool calls on the native transport.** The model wrote the tool call in the
  XML format. The parser read it, and CAMEL ran the tool. The ID of the call
  was `functions.add:0`.
- **The endpoint and the renderer.** For the same request with one tool, the
  endpoint and the renderer counted the same number of prompt tokens. With
  version 0.2, the counts for `Qwen/Qwen3.5-4B` were 331 and 322. See
  [Tool declaration difference](#tool-declaration-difference).
- **Training.** `train` ran four steps in two epochs with a validation pass.
  `tokens_used` was equal to `plan.planned_tokens`.
- **Training that continues from a checkpoint.** One run continued from the
  sampler path, and one run continued from the state path. The loss of the
  first step was the same number for the two, and it was smaller than the loss
  of the base model for the same example.
- **The checkpoint.** `create_tinker_model` loaded the checkpoint with
  `renderer=result.renderer_config`, on the native transport. The `"openai"`
  transport loaded the checkpoint path also. The two transports sampled from
  it.
- **A response that stops at `max_tokens`.** For `Qwen/Qwen3.5-4B`, the two
  choices of the request with `n=2` stopped in the reasoning, at 48 tokens.
  The parser did not read them. The full text was in `content`, and
  `finish_reason` was `"length"`. For `Qwen/Qwen4-35B-A3B`, the two choices
  were complete.

We did not run `examples/minimal_loop.py` with version 0.3 on the live
service. The offline test of the example passes.

What the live tests do not operate is the same as on 2026-12-21. See the end
of the next section.

## Live test results (2026-12-21)

These results are for camel-tinker 0.2, with the renderers of tinker-cookbook
0.8.2.

We ran `tests/test_live.py` with two models, on Python 3.12, with
tinker-cookbook 0.8.2, tinker 0.43.0, and camel-ai 0.2.90. The ten tests
passed with each model.

| | `Qwen/Qwen3.5-4B` | `Qwen/Qwen4-35B-A3B` |
| --- | --- | --- |
| Renderer | `qwen3_5` | `qwen4_high_reasoning` |
| Result | 10 passed in 295 seconds | 10 passed in 321 seconds |
| Examples that are exact | All | All |
| Sampling requests | 16 | 16 |
| Prompt tokens, approximately | 3,950 | 3,000 |
| Response tokens, approximately | 1,060 | 800 |
| Training tokens of the first run | 3,338 | 2,362 |
| Training tokens of each of the two continued runs | 1,669 | 1,181 |
| Loss of the base model for the first example | 0.139 | 0.069 |
| Loss for the same example at the start of a continued run | 0.011 | 0.0006 |
| Prompt tokens for one request, endpoint and renderer | 331 and 322 | 233 and 233 |

Earlier runs on the same day had four tests and then eight tests. They passed
too. A run with `Qwen/Qwen3-8B` could not start, because Tinker does not sample
from that model.

What the runs showed, for the two models:

- **The training prompts were the prompts that Tinker sampled from.** The plan
  reported `num_exact_examples` equal to the number of examples and
  `num_prompt_mismatches` equal to 0. This was true for each of the three
  native runs: 2 of 2 examples, 2 of 2 examples, and 4 of 4 examples.
- **The stop token.** Each recorded response of the native transport that the
  token limit did not stop ended with the stop token. The renderer reported
  `stop_sequence` for each of them.
- **Tool calls on the native transport.** The model wrote the tool call in the
  XML format. The renderer parsed it, and CAMEL ran the tool.
- **The asynchronous client.** `ChatAgent.astep` completed a step with a tool.
  The records had the agent ID of the tag.
- **`top_k`, `timeout`, and `n`.** The SDK accepted `top_k=50` and a time limit
  of 300 seconds. A request with `n=2` gave two choices. The record had the
  sampled tokens of the two choices.
- **Training.** `train` made a LoRA training client and ran four steps in two
  epochs.
  - The learning rate decreased linearly from `1e-4` to `2.5e-5`.
  - Each epoch ended with a validation pass (`forward`).
  - `tokens_used` was equal to `plan.planned_tokens`.
  - `train` saved a sampler checkpoint and a training state. The two had a
    lifetime of 3600 seconds.
- **Training that continues from a checkpoint.** One run continued from the
  sampler path, and one run continued from the state path.
  - The first step of a continued run trains the same example as the first
    step of the first run. A new adapter gives the loss of the base model for
    this example. The continued runs gave a much smaller loss. See the table.
  - The loss was the same number for the sampler path and for the state path.
  - Tinker reported the base model and the LoRA rank of the checkpoint. The
    run kept rank 4, although the configuration had rank 32.
  - `create_tinker_model` loaded the checkpoint of each continued run.
- **The checkpoint.** `create_tinker_model` loaded the checkpoint path on the
  native transport and on the `"openai"` transport. The two transports sampled
  from it.
- **The `"openai"` transport.** See
  [Tinker OpenAI-compatible endpoint](#tinker-openai-compatible-endpoint-beta).
  - The endpoint returned tool calls, and a CAMEL agent completed a step with a
    tool.
  - `build_conversations` and a dry run of `train` made one example for each
    recorded response. The plan had no exact example, because the endpoint
    returns no token IDs.
  - The endpoint accepted a base model name.
  - For the prompt tokens of the endpoint and of the renderer, see
    [Tool declaration difference](#tool-declaration-difference).
- **A response that stops at `max_tokens`.** The two choices of the request
  with `n=2` stopped in the reasoning, at 48 tokens. The renderer did not parse
  them, and the full text was in `content`. `finish_reason` was `"length"`.

We also ran `examples/minimal_loop.py --train` with `Qwen/Qwen4-35B-A3B`:

- The agent answered the four questions correctly. Two responses had two tool
  calls each.
- The plan had 8 examples, and all were exact.
- Training used 6,622 tokens.
- The trained checkpoint answered the last question correctly.
- The recorded sampling used 2,878 prompt tokens and 441 response tokens.

What the live tests do not operate:

- Models other than these two. Tinker does not sample from a model with the
  `qwen3` renderer now.
- A training run on records from the `"openai"` transport. The live tests do
  only the dry run for these records.
- The stored credentials of the SDK.

## Other references

- **microsoft/agent-lightning.**
  - The `examples/` folder on `main` contains no Tinker example.
  - The README gives links to two blog posts about Tinker. We did not read
    them.
  - We did not copy code from this repository.
  - The README also gives a link to a vLLM post with the title "No More
    Retokenization Drift". That title names the problem that the sampled token
    IDs prevent in camel-tinker.
- **SakanaAI/mass.** We did not use this repository.
