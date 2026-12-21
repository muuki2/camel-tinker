"""Live tests against the real Tinker API. They cost money; keep them tiny.

Run with::

    TINKER_API_KEY=... TINKER_BASE_MODEL=Qwen/Qwen3.5-4B pytest -m live --run-live

They are skipped unless ``--run-live`` is passed and ``TINKER_API_KEY`` is set.
``TINKER_BASE_MODEL`` must name a chat model whose renderer supports tools.
One tiny LoRA checkpoint is trained (rank 4, two epochs with a validation pass,
at most 20k training tokens). Two runs of one epoch then continue from it. The
checkpoints expire after an hour.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import pytest
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool
from openai import OpenAI

from camel_tinker import (
    Conversation,
    TrainConfig,
    TrainingPlan,
    TrainResult,
    TrajectoryRecorder,
    build_conversations,
    create_tinker_model,
    train,
)
from camel_tinker.backend import API_KEY_ENV, DEFAULT_OPENAI_BASE_URL, OPENAI_BASE_URL_ENV
from camel_tinker.rendering import load_renderer, to_renderer_messages

from .agent_helpers import add

pytestmark = pytest.mark.live

MAX_TOKENS = 1024
SYSTEM = "You are a calculator. Always use the add tool for additions, then state the result."
QUESTIONS = ["Use the add tool to compute 17 + 25.", "Use the add tool to compute 120 + 7."]


@pytest.fixture(scope="module")
def base_model() -> str:
    name = os.environ.get("TINKER_BASE_MODEL")
    if not name:
        pytest.skip("set TINKER_BASE_MODEL to a chat model with tool support")
    return name


def agent(model: Any, *, tools: bool = True) -> ChatAgent:
    return ChatAgent(
        system_message=SYSTEM,
        model=model,
        tools=[FunctionTool(add)] if tools else None,
        max_iteration=3,
    )


def records_of(recorder: TrajectoryRecorder) -> list[dict[str, Any]]:
    return [json.loads(line) for line in recorder.path.read_text().splitlines()]


def assert_complete_responses_end_with_the_stop_token(records: list[dict[str, Any]]) -> None:
    """Assumption of the native transport: the sampled tokens end with the stop token.

    The renderer then reports a stop sequence for each response that the token
    limit did not cut.
    """
    endings = [(r["finish_reason"], r["tinker"]["termination"]) for r in records]
    print("native finish reasons and terminations:", endings)
    assert all(end == "stop_sequence" for finish, end in endings if finish != "length")


def assert_every_example_is_exact(plan: TrainingPlan) -> None:
    """The prompts that training rebuilds are the prompts that Tinker sampled from."""
    examples = plan.num_train_examples + plan.num_validation_examples
    assert examples > 0
    assert plan.num_prompt_mismatches == 0
    assert plan.num_exact_examples == examples


def test_native_agent_runs_with_tools_and_records(base_model: str, tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    # top_k and timeout also go to the real SDK here.
    model = create_tinker_model(
        base_model,
        recorder=recorder,
        timeout=300,
        model_config_dict={"max_tokens": MAX_TOKENS, "top_k": 50},
    )
    with recorder.tag(agent_id="calculator"):
        response = agent(model).step(QUESTIONS[0])
    print("native tool calls:", response.info["tool_calls"])
    print("native answer:", response.msgs[0].content if response.msgs else None)
    records = records_of(recorder)
    assert records
    assert_complete_responses_end_with_the_stop_token(records)

    conversations = build_conversations(recorder.path, include_truncated=True)
    assert conversations
    assert any("tinker_sampled" in m for m in conversations[0].messages)

    config = TrainConfig(base_model=base_model, max_train_tokens=1)
    plan = train(conversations, config, dry_run=True).plan  # no call to Tinker
    print("native plan:", plan.summary())
    assert_every_example_is_exact(plan)


def test_native_agent_runs_asynchronously(base_model: str, tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    model = create_tinker_model(
        base_model, recorder=recorder, timeout=300, model_config_dict={"max_tokens": MAX_TOKENS}
    )

    async def step() -> Any:
        with recorder.tag(agent_id="calculator"):
            return await agent(model).astep(QUESTIONS[0])

    response = asyncio.run(step())
    print("async tool calls:", response.info["tool_calls"])
    assert response.msgs
    records = records_of(recorder)
    assert records
    assert {r["agent_id"] for r in records} == {"calculator"}
    assert_complete_responses_end_with_the_stop_token(records)

    conversations = build_conversations(recorder.path, include_truncated=True)
    config = TrainConfig(base_model=base_model, max_train_tokens=1)
    plan = train(conversations, config, dry_run=True).plan  # no call to Tinker
    print("async plan:", plan.summary())
    assert_every_example_is_exact(plan)


def test_native_request_with_two_choices(base_model: str, tmp_path: Path) -> None:
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    model = create_tinker_model(
        base_model, recorder=recorder, model_config_dict={"max_tokens": 48, "n": 2}
    )
    completion: Any = model.run([{"role": "user", "content": "Name one colour."}])
    print("two choices:", [(c.finish_reason, c.message.content) for c in completion.choices])
    assert len(completion.choices) == 2

    (record,) = records_of(recorder)
    assert record["num_choices"] == 2
    (alternative,) = record["alternatives"]
    first = record["tinker"]["completion_token_ids"]
    second = alternative["tinker"]["completion_token_ids"]
    assert first and second
    assert record["usage"]["completion_tokens"] == len(first) + len(second)


def test_openai_transport_accepts_a_base_model_name(base_model: str) -> None:
    """The Tinker documentation does not say that the endpoint accepts a base model name."""
    model = create_tinker_model(
        base_model, transport="openai", model_config_dict={"max_tokens": 32}
    )
    completion: Any = model.run([{"role": "user", "content": "Say hello."}])
    print("base model name on the endpoint:", completion.choices[0].finish_reason, completion.usage)
    assert completion.choices
    assert completion.usage.completion_tokens > 0


@pytest.fixture(scope="module")
def recorded_conversations(
    base_model: str, tmp_path_factory: pytest.TempPathFactory
) -> list[Conversation]:
    recorder = TrajectoryRecorder(tmp_path_factory.mktemp("live") / "t.jsonl")
    model = create_tinker_model(
        base_model, recorder=recorder, model_config_dict={"max_tokens": MAX_TOKENS}
    )
    for question in QUESTIONS:
        recorder.new_run()
        with recorder.tag(agent_id="calculator"):
            agent(model).step(question)
    return build_conversations(recorder.path, include_truncated=True)


def training_config(base_model: str) -> TrainConfig:
    return TrainConfig(
        base_model=base_model,
        max_train_tokens=20_000,
        lora_rank=4,
        learning_rate=1e-4,
        # Two conversations: one for training and one for validation. Two epochs
        # of two steps, so the learning rate changes and each epoch validates.
        epochs=2,
        batch_size=1,
        validation_split=0.5,
        checkpoint_ttl_seconds=3600,
        save_state=True,
    )


@pytest.fixture(scope="module")
def tiny_checkpoint(base_model: str, recorded_conversations: list[Conversation]) -> TrainResult:
    config = training_config(base_model)
    plan = train(recorded_conversations, config, dry_run=True).plan
    print("live training plan:", plan.summary())
    assert_every_example_is_exact(plan)
    result = train(recorded_conversations, config)
    print("live checkpoint:", result.sampler_path, "tokens:", result.tokens_used)
    print("live training state:", result.state_path)
    return result


def test_training_ran_each_step_and_the_validation_pass(tiny_checkpoint: TrainResult) -> None:
    plan, metrics, validation = (
        tiny_checkpoint.plan,
        tiny_checkpoint.metrics,
        tiny_checkpoint.validation,
    )
    print("live training steps:", metrics)
    print("live validation:", validation)
    assert plan.num_validation_examples > 0
    assert plan.total_steps > 1
    assert len(metrics) == plan.total_steps
    assert all(math.isfinite(step["train_nll"]) for step in metrics)
    rates = [step["learning_rate"] for step in metrics]
    assert rates == sorted(rates, reverse=True)
    assert rates[0] > rates[-1] > 0

    assert len(validation) == plan.epochs
    assert all(math.isfinite(epoch["validation_nll"]) for epoch in validation)
    assert tiny_checkpoint.tokens_used == plan.planned_tokens


@pytest.mark.parametrize("kind", ["sampler_path", "state_path"])
def test_training_continues_from_a_checkpoint(
    kind: str,
    tiny_checkpoint: TrainResult,
    recorded_conversations: list[Conversation],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The SDK documents the state path. Tinker also accepts the sampler path."""
    checkpoint = getattr(tiny_checkpoint, kind)
    assert checkpoint is not None and checkpoint.startswith("tinker://")
    config = dataclasses.replace(
        training_config(tiny_checkpoint.base_model),
        epochs=1,
        lora_rank=32,  # not used: the run keeps the rank of the checkpoint
        resume_from=checkpoint,
        save_state=False,
    )
    with caplog.at_level(logging.INFO, logger="camel_tinker.trainer"):
        continued = train(recorded_conversations, config)
    print(f"continued from the {kind}:", continued.sampler_path, continued.metrics)

    assert continued.sampler_path is not None
    assert continued.sampler_path != tiny_checkpoint.sampler_path
    assert continued.plan.resume_from == checkpoint
    assert continued.tokens_used == continued.plan.planned_tokens
    # The checkpoint has rank 4. A new adapter would have rank 32.
    assert "LoRA rank 4" in caplog.text

    # The first step of the two runs trains the same example. A new adapter gives
    # the loss of the base model there, which the first run measured. Trained
    # weights give a different loss.
    base_step, first_step = tiny_checkpoint.metrics[0], continued.metrics[0]
    assert first_step["num_tokens"] == base_step["num_tokens"]
    print("loss of the base model and of the checkpoint:", base_step["train_nll"], first_step)
    assert abs(first_step["train_nll"] - base_step["train_nll"]) > 0.01 * base_step["train_nll"]

    model = create_tinker_model(
        continued.sampler_path,
        base_model=continued.base_model,
        renderer_name=continued.renderer_name,
        model_config_dict={"max_tokens": 64},
    )
    completion: Any = model.run([{"role": "user", "content": "Say hello."}])
    assert completion.usage.completion_tokens > 0


def test_trained_checkpoint_reloads_on_the_native_transport(tiny_checkpoint: TrainResult) -> None:
    assert tiny_checkpoint.sampler_path is not None
    assert tiny_checkpoint.sampler_path.startswith("tinker://")
    assert tiny_checkpoint.tokens_used <= 20_000
    model = create_tinker_model(
        tiny_checkpoint.sampler_path,
        base_model=tiny_checkpoint.base_model,
        renderer_name=tiny_checkpoint.renderer_name,
        model_config_dict={"max_tokens": 256},
    )
    response = agent(model, tools=False).step("What is 2 + 2? Answer with a number.")
    assert response.msgs
    print("reloaded answer:", response.msgs[0].content)


def test_openai_endpoint_passes_tool_calls_through(tiny_checkpoint: TrainResult) -> None:
    """Answers the open question: does the OpenAI-compatible endpoint return tool_calls?"""
    assert tiny_checkpoint.sampler_path is not None
    client = OpenAI(
        base_url=os.environ.get(OPENAI_BASE_URL_ENV) or DEFAULT_OPENAI_BASE_URL,
        api_key=os.environ[API_KEY_ENV],
    )
    messages: Any = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTIONS[0]},
    ]
    tools: Any = [FunctionTool(add).get_openai_tool_schema()]
    completion = client.chat.completions.create(
        model=tiny_checkpoint.sampler_path,
        messages=messages,
        tools=tools,
        tool_choice="required",
        max_tokens=MAX_TOKENS,
    )
    message = completion.choices[0].message
    print("openai endpoint message:", message.model_dump())
    assert message.tool_calls, "the endpoint returned no tool_calls despite tool_choice=required"
    call: Any = message.tool_calls[0]
    assert call.function.name == "add"


def test_openai_transport_runs_a_tool_using_agent_and_its_records_give_examples(
    tiny_checkpoint: TrainResult, tmp_path: Path
) -> None:
    assert tiny_checkpoint.sampler_path is not None
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    model = create_tinker_model(
        tiny_checkpoint.sampler_path,
        transport="openai",
        recorder=recorder,
        model_config_dict={"max_tokens": MAX_TOKENS},
    )
    with recorder.tag(agent_id="calculator"):
        response = agent(model).step(QUESTIONS[1])
    print("openai transport tool calls:", response.info["tool_calls"])
    assert response.msgs

    # The endpoint and the tinker-cookbook renderer do not make the same prompt
    # for a request with tools. This line shows the two prompt lengths.
    records = records_of(recorder)
    renderer = load_renderer(tiny_checkpoint.base_model, tiny_checkpoint.renderer_name)
    lengths = [
        (
            r["usage"]["prompt_tokens"],
            renderer.build_generation_prompt(
                to_renderer_messages(r["messages"], r["tools"], renderer)
            ).length,
        )
        for r in records
    ]
    print("prompt tokens (endpoint, renderer):", lengths)

    # The responses of the real endpoint must give training examples.
    conversations = build_conversations(recorder.path, include_truncated=True)
    assert conversations
    config = TrainConfig(base_model=tiny_checkpoint.base_model, max_train_tokens=1)
    plan = train(conversations, config, dry_run=True).plan  # no call to Tinker
    print("openai transport plan:", plan.summary())
    assert plan.num_train_examples == len(records)
    assert plan.num_skipped_examples == 0
    # The endpoint returns no token IDs: there is nothing to compare with inference.
    assert plan.num_exact_examples == 0
    assert plan.num_prompt_mismatches == 0
