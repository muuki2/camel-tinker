"""Live tests against the real Tinker API. They cost money; keep them tiny.

Run with::

    TINKER_API_KEY=... TINKER_BASE_MODEL=Qwen/Qwen3.5-4B pytest -m live --run-live

They are skipped unless ``--run-live`` is passed and ``TINKER_API_KEY`` is set.
``TINKER_BASE_MODEL`` must name a chat model whose renderer supports tools.
One tiny LoRA checkpoint is trained (rank 4, at most 20k training tokens) and
expires after an hour.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool
from openai import OpenAI

from camel_tinker import (
    TrainConfig,
    TrainingPlan,
    TrainResult,
    TrajectoryRecorder,
    build_conversations,
    create_tinker_model,
    train,
)
from camel_tinker.backend import API_KEY_ENV, DEFAULT_OPENAI_BASE_URL, OPENAI_BASE_URL_ENV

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
    records = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert records

    # Assumption of the native transport: the sampled tokens end with the stop
    # token, so the renderer reports a stop sequence for each complete response.
    endings = [(r["finish_reason"], r["tinker"]["termination"]) for r in records]
    print("native finish reasons and terminations:", endings)
    assert all(end == "stop_sequence" for finish, end in endings if finish != "length")

    conversations = build_conversations(recorder.path, include_truncated=True)
    assert conversations
    assert any("tinker_sampled" in m for m in conversations[0].messages)

    config = TrainConfig(base_model=base_model, max_train_tokens=1)
    plan = train(conversations, config, dry_run=True).plan  # no call to Tinker
    print("native plan:", plan.summary())
    assert_every_example_is_exact(plan)


@pytest.fixture(scope="module")
def tiny_checkpoint(base_model: str, tmp_path_factory: pytest.TempPathFactory) -> TrainResult:
    recorder = TrajectoryRecorder(tmp_path_factory.mktemp("live") / "t.jsonl")
    model = create_tinker_model(
        base_model, recorder=recorder, model_config_dict={"max_tokens": MAX_TOKENS}
    )
    for question in QUESTIONS:
        recorder.new_run()
        with recorder.tag(agent_id="calculator"):
            agent(model).step(question)
    conversations = build_conversations(recorder.path, include_truncated=True)
    config = TrainConfig(
        base_model=base_model,
        max_train_tokens=20_000,
        lora_rank=4,
        learning_rate=1e-5,
        epochs=1,
        batch_size=8,
        checkpoint_ttl_seconds=3600,
    )
    plan = train(conversations, config, dry_run=True).plan
    print("live training plan:", plan.summary())
    assert_every_example_is_exact(plan)
    result = train(conversations, config)
    print("live checkpoint:", result.sampler_path, "tokens:", result.tokens_used)
    return result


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


def test_openai_transport_runs_a_tool_using_agent(tiny_checkpoint: TrainResult) -> None:
    assert tiny_checkpoint.sampler_path is not None
    model = create_tinker_model(
        tiny_checkpoint.sampler_path,
        transport="openai",
        model_config_dict={"max_tokens": MAX_TOKENS},
    )
    response = agent(model).step(QUESTIONS[1])
    print("openai transport tool calls:", response.info["tool_calls"])
    assert response.msgs
