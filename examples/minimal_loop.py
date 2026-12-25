"""Minimal loop: run an agent with tools, record it, train, load the checkpoint, ask.

The script does these steps:

1. It runs a CAMEL agent with calculator tools on a Tinker model. It does this
   for each question, with the trajectory recorder on.
2. It makes one training conversation for each run. Then it trains a LoRA
   adapter on these conversations.
3. It loads the new checkpoint and asks it one question.

WARNING: This script calls the Tinker API and costs money. Sampling costs
money also without --train.

Set these environment variables:

    TINKER_API_KEY     Your Tinker API key.
    TINKER_BASE_MODEL  A chat model with tool support, for example Qwen/Qwen3.5-4B.

Usage:

    python examples/minimal_loop.py            # Sample, record, and do a dry run.
    python examples/minimal_loop.py --train    # Also train, load, and ask.

The script writes its output to runs/minimal/: trajectories.jsonl and
conversations.jsonl.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

from camel.agents import ChatAgent
from camel.toolkits import FunctionTool

from camel_tinker import (
    TrainConfig,
    TrajectoryRecorder,
    build_conversations,
    create_tinker_model,
    save_conversations,
    train,
)

SYSTEM_PROMPT = (
    "You are a careful calculator. Use the tools for every arithmetic step, "
    "then reply with the final number."
)
QUESTIONS = [
    "What is 17 + 25?",
    "What is 12 * 7?",
    "What is (3 + 4) * 6?",
    "What is 250 + 250 * 2?",
]
FINAL_QUESTION = "What is 13 * 11 + 4?"


def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a (int): The first integer.
        b (int): The second integer.

    Returns:
        int: The sum.
    """
    return a + b


def multiply(a: int, b: int) -> int:
    """Multiply two integers.

    Args:
        a (int): The first integer.
        b (int): The second integer.

    Returns:
        int: The product.
    """
    return a * b


def make_agent(model: Any) -> ChatAgent:
    return ChatAgent(
        system_message=SYSTEM_PROMPT,
        model=model,
        tools=[FunctionTool(add), FunctionTool(multiply)],
        max_iteration=6,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an agent with tools, record it, train, load the checkpoint, ask."
    )
    parser.add_argument(
        "--transport", choices=["native", "openai"], default="native", help="Transport to Tinker."
    )
    parser.add_argument(
        "--model",
        help="Model for step 1. The default is TINKER_BASE_MODEL. The openai transport "
        "can need a tinker:// checkpoint path.",
    )
    parser.add_argument(
        "--train", action="store_true", help="Also train, load, and ask. This costs more."
    )
    parser.add_argument(
        "--out", type=Path, default=Path("runs/minimal"), help="Folder for the output files."
    )
    parser.add_argument(
        "--max-tokens", type=int, default=1024, help="Token limit for each completion."
    )
    parser.add_argument(
        "--max-train-tokens", type=int, default=50_000, help="Hard limit on training tokens."
    )
    parser.add_argument(
        "--checkpoint-ttl", type=int, default=24 * 3600, help="Checkpoint lifetime in seconds."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "camel", "root"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    base_model = os.environ.get("TINKER_BASE_MODEL")
    if not base_model:
        sys.exit("Set TINKER_BASE_MODEL, for example Qwen/Qwen3.5-4B.")
    if not os.environ.get("TINKER_API_KEY"):
        sys.exit("Set TINKER_API_KEY.")

    request_defaults = {"max_tokens": args.max_tokens}
    recorder = TrajectoryRecorder(args.out / "trajectories.jsonl")
    model = create_tinker_model(
        args.model or base_model,
        transport=args.transport,
        base_model=base_model,
        recorder=recorder,
        model_config_dict=request_defaults,
    )

    # Step 1: Run the agent on each question. Each question is a different run.
    for index, question in enumerate(QUESTIONS):
        recorder.new_run(f"episode-{index}")
        with recorder.tag(agent_id="calculator"):
            response = make_agent(model).step(question)
        answer = response.msgs[0].content if response.msgs else "(no answer)"
        calls = [f"{c.tool_name}{c.args}" for c in response.info["tool_calls"]]
        print(f"[run {index}] {question} -> {answer!r} tools={calls}")

    # Step 2: Make the dataset and train.
    conversations = build_conversations(recorder.path)
    save_conversations(conversations, args.out / "conversations.jsonl")
    if not conversations:
        sys.exit("The recorder found no turns for training.")

    config = TrainConfig(
        base_model=base_model,
        max_train_tokens=args.max_train_tokens,
        lora_rank=8,
        learning_rate=1e-4,
        epochs=2,
        batch_size=4,
        checkpoint_ttl_seconds=args.checkpoint_ttl,
    )
    plan = train(conversations, config, dry_run=True).plan
    print("Plan:", plan.summary())
    if not args.train:
        print("This was a dry run. To train, add --train.")
        return

    result = train(conversations, config)
    print(f"Training used {result.tokens_used} tokens. Checkpoint: {result.sampler_path}")
    assert result.sampler_path is not None

    # Step 3: Load the checkpoint and ask one question.
    tuned = create_tinker_model(
        result.sampler_path,
        transport=args.transport,
        base_model=result.base_model,
        # For the openai transport, the Tinker server renders. It takes no renderer.
        renderer=result.renderer_config if args.transport == "native" else None,
        model_config_dict=request_defaults,
    )
    response = make_agent(tuned).step(FINAL_QUESTION)
    answer = response.msgs[0].content if response.msgs else "(no answer)"
    print(f"[tuned] {FINAL_QUESTION} -> {answer!r}")


if __name__ == "__main__":
    main()
