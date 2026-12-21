# API notes

This file lists the parts of the dependencies that camel-tinker uses. On
2026-12-18, we examined the installed source code and the public documentation.
On 2026-12-20, we examined the items again that have this date. If you upgrade
one of these packages, examine these items again.

On 2026-12-21, we ran the live tests on the Tinker service. For the results,
see [Live test results](#live-test-results-2026-12-21).

Each item that comes from the original list of assumptions has one of these
labels:

- **Assumption: correct.** The source code agrees with the assumption.
- **Assumption: incorrect.** The source code does not agree. The item gives
  the correct data.
- **Verified on the live service.** The live tests of 2026-12-21 showed it.

## Versions

| Package | Version | Notes |
| --- | --- | --- |
| camel-ai | 0.2.90 | The latest stable release on PyPI. 0.2.91a7 is a pre-release. |
| tinker | 0.43.0 | tinker-cookbook installs it. |
| tinker-cookbook | 0.8.2 | |
| tml-renderers | 0.5.2 | tinker-cookbook installs it. |
| openai | 3.73.0 | |
| transformers | 5.27.1 | tinker-cookbook installs it. |
| torch | 2.16.0 | tinker-cookbook installs it. |
| mcp | 1.30.0 | Pinned below version 2. See [Environment](#environment). |
| Python | 3.12.13 and 3.11.12 | All tests pass on the two versions. CI also runs them on Python 3.13. |

On 2026-12-20, a new installation got tinker-cookbook 0.8.4 and openai 3.74.1.
All offline tests pass with these versions too.

All offline tests also pass with the lowest versions that `pyproject.toml`
permits: camel-ai 0.2.90, tinker 0.43.0, tinker-cookbook 0.8.2, openai 1.99.2,
pydantic 2.10.6, torch 2.10.0, and mcp 1.3.0, on Python 3.11. A CI job tests
these versions.

Sources:

- The installed packages in `site-packages`.
- <https://tinker-docs.thinkingmachines.ai>
- <https://docs.camel-ai.org>

## Environment

- **Python 3.11 is the minimum version.** `tinker` 0.43.0, `tinker-cookbook`
  0.8.2, and `tml-renderers` 0.5.2 declare `Requires-Python: >=3.11`. Thus,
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
- **Direct imports.** camel-tinker imports `tinker`, `torch`, and `pydantic`.
  The requirements name them, although tinker-cookbook and openai install them
  too.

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
- **`save_state`.** **Assumption: correct.**
  `save_state(name, ttl_seconds=None, ...)` saves a training state that you can
  continue later.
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
  puts this text in `content`, because the tinker-cookbook renderer does not
  parse a response that has no stop token.
- **Chat template.** The documentation does not identify the chat template of
  the server. The tinker-cookbook Qwen3 renderer says that it agrees with the
  Hugging Face template. Other sources say that the endpoint uses that
  template. On the live service, the endpoint did not count the same number of
  prompt tokens as the tinker-cookbook renderer. See
  [Tool declaration difference](#tool-declaration-difference).

## tinker-cookbook (0.8.2)

Files:

- `tinker_cookbook/renderers/`: `__init__.py`, `base.py`, and `qwen3.py`.
- `tinker_cookbook/model_info.py` and `tinker_cookbook/tokenizer_utils.py`.
- `tinker_cookbook/supervised/`: `common.py` and `data.py`.
- `tinker_cookbook/recipes/sl_loop.py` and `tinker_cookbook/recipes/chat_sl/`.

- **Renderer selection.**
  - `renderers.get_renderer(name, tokenizer, image_processor=None,
    model_name=None)` makes a renderer.
  - `model_info.get_recommended_renderer_name(model_name)` gives the
    recommended renderer.
  - The text recipes give no image processor, also for models with vision
    support.
- **Qwen3.5 renderers.** We examined them on 2026-12-20.
  - `get_recommended_renderer_name("Qwen/Qwen3.5-4B")` gives `qwen3_5`.
  - These renderers write a tool call as XML: `<function=name>` and
    `<parameter=name>`.
  - The generation prompt of `qwen3_5` ends with `<think>\n`. Thus, the sampled
    tokens start in the think block.
  - `tests/test_render_match.py` examines `qwen3_5` and
    `qwen3_5_disable_thinking`. For these renderers, the text that training
    renders again is the same as the sampled text.
  - `qwen3_5_preserve_thinking` keeps the reasoning of earlier turns in the
    prompt. The other Qwen3 and Qwen3.5 renderers remove it. CAMEL does not
    send this reasoning back, so this renderer changes nothing for a CAMEL
    agent. For a caller that does send it back, a test in
    `tests/test_render_match.py` examines that training keeps it.
- **Tokenizer.** `tokenizer_utils.get_tokenizer(model_name)` loads the Hugging
  Face tokenizer and keeps it in a cache. For Llama 3, it loads a copy that has
  no access restriction. For Inkling, it uses tml-renderers.
- **`build_generation_prompt`.** `Renderer.build_generation_prompt(messages,
  role="assistant", prefill=None)` returns a `ModelInput`.
- **Supervised examples.**
  - `build_supervised_example(messages, train_on_what)` returns
    `(ModelInput, weights)`.
  - `build_supervised_examples(...)` makes one example for each assistant
    turn. It does this for renderers that do not have the "extension
    property".
- **`parse_response`.**
  - `parse_response(tokens)` returns `(Message, ParseTermination)`.
  - The values of `ParseTermination` are `STOP_SEQUENCE`, `EOS`, and
    `MALFORMED`. This type replaced an older boolean.
  - A tool call is a `ToolCall`. A tool call that the renderer cannot parse is
    an `UnparsedToolCall(raw_text, error)`.
- **`get_stop_sequences`.** It returns `list[int]` or `list[str]`.
- **Tools in the prompt.**
  - `create_conversation_prefix_with_tools(tools, system_prompt)` puts the tool
    specifications into the system message.
  - Renderers without a tool format raise `NotImplementedError`. Examples:
    `role_colon` and `llama3`.
  - All base models (not chat models) use `role_colon`. Thus, base models
    cannot use tools.
- **`TrainOnWhat`.** The values are `LAST_ASSISTANT_MESSAGE`,
  `LAST_ASSISTANT_TURN`, `ALL_ASSISTANT_MESSAGES`, `ALL_MESSAGES`,
  `ALL_TOKENS`, `ALL_USER_AND_SYSTEM_MESSAGES`, and `CUSTOMIZED`.
- **Datums and loss.**
  - `supervised.common.datum_from_model_input_weights(model_input, weights,
    max_length=None, reduction="none")` moves the targets by one token for
    next-token prediction.
  - The supervised recipes use `reduction="mean"`.
  - `compute_mean_nll(logprobs, weights)` calculates the loss.
- **`recipes/sl_loop.py`.** **Assumption: correct.**
  - The loop calls `forward_backward(batch, "cross_entropy")`.
  - Then it calls `optim_step(AdamParams(lr, beta1=0.9, beta2=0.95,
    eps=1e-8))`.
  - The learning rate decreases linearly.
  - camel-tinker uses the same pattern.

### Renderer difference

We found a difference between two renderers. It occurs for an assistant turn
that has reasoning, no text, and a tool call.

The Hugging Face Qwen3 template gives this text. We examined it with
`Qwen/Qwen3-8B` and `transformers.apply_chat_template`.

    <think>\nI should call add.\n</think>\n\n<tool_call>...

`Qwen3Renderer.build_supervised_example` in tinker-cookbook 0.8.2 and 0.8.4
gives one newline more:

    <think>\nI should call add.\n</think>\n\n\n<tool_call>...

The cause: its `has_text` check counts the think block as text. On 2026-12-21,
the `main` branch of tinker-cookbook had the same code, and tinker-cookbook
had no report for this difference.

`Qwen3_5Renderer` does not have this difference. We examined five types of
turn: with and without reasoning, text, and a tool call.

The effect: if training renders such a turn again from text, the model learns
a newline that it did not write.

How camel-tinker prevents the effect:

- The native transport records the sampled token IDs. Training uses these
  tokens. Thus, the native transport is not affected.
- The `openai` transport returns only text. Thus, training renders its turns
  again, and the difference affects them.
- `tests/test_rendering.py` contains an xfail test for this difference. When
  tinker-cookbook corrects the renderer, this test passes.

### Tool declaration difference

We found this difference on 2026-12-21, with `Qwen/Qwen3.5-4B` and one tool.

The tinker-cookbook renderers write each tool into the system message as the
function object only:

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

## Live test results (2026-12-21)

We ran `tests/test_live.py` with `Qwen/Qwen3.5-4B`, on Python 3.12 with the
versions in the [Versions](#versions) table. The eight tests passed in 148
seconds.

The run made 14 sampling requests and one training run:

- Sampling: approximately 3,900 prompt tokens and 1,100 response tokens.
- Training: 3,412 tokens. This is two epochs of 853 training tokens and 853
  validation tokens. The LoRA rank was 4.

An earlier run on the same day had four tests. It passed too, with one
training step of 1,707 tokens.

What the run showed:

- **The training prompts were the prompts that Tinker sampled from.** The plan
  reported `num_exact_examples` equal to the number of examples and
  `num_prompt_mismatches` equal to 0. This was true for each of the three
  native runs: 2 of 2 examples, 2 of 2 examples, and 4 of 4 examples.
- **The stop token.** Each recorded response of the native transport that the
  token limit did not stop ended with the stop token. The renderer reported
  `stop_sequence` for each of them.
- **Tool calls on the native transport.** The model wrote the tool call in the
  XML format of Qwen3.5. The renderer parsed it, and CAMEL ran the tool.
- **The asynchronous client.** `ChatAgent.astep` completed a step with a tool.
  The records had the agent ID of the tag.
- **`top_k`, `timeout`, and `n`.** The SDK accepted `top_k=50` and a time limit
  of 300 seconds. A request with `n=2` gave two choices. The record had the
  sampled tokens of the two choices.
- **Training.** `train` made a LoRA training client and ran four steps in two
  epochs.
  - The learning rate decreased linearly from `1e-5` to `2.5e-6`.
  - Each epoch ended with a validation pass (`forward`).
  - `tokens_used` was equal to `plan.planned_tokens`.
  - `train` saved a sampler checkpoint with a lifetime of 3600 seconds.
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
  - The endpoint counted 331 and 388 prompt tokens for the two requests of the
    step. The renderer gives 322 and 379 for the same requests. See
    [Tool declaration difference](#tool-declaration-difference).
- **A response that stops at `max_tokens`.** The two choices of the request
  with `n=2` stopped in the reasoning, at 48 tokens. The renderer did not parse
  them, and the full text was in `content`. `finish_reason` was `"length"`.

What the live tests do not operate:

- Models other than `Qwen/Qwen3.5-4B`.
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
