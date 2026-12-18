"""A small CAMEL setup shared by the agent-level tests."""

from __future__ import annotations

from typing import Any

from camel.agents import ChatAgent
from camel.toolkits import FunctionTool

SYSTEM_PROMPT = "You are a calculator. Use the add tool for arithmetic."
QUESTION = "What is 2+3?"

# What a Qwen3 thinking model emits for the two turns, after the generation prompt.
NATIVE_TOOL_CALL = (
    '<think>\nI should call add.\n</think>\n\n<tool_call>\n{"name": "add", '
    '"arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>'
)
NATIVE_FINAL = "<think>\nThe tool returned 5.\n</think>\n\nThe answer is 5.<|im_end|>"

# The same two turns as an OpenAI-compatible server returns them.
OPENAI_TOOL_CALL: dict[str, Any] = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_add_1",
            "type": "function",
            "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
        }
    ],
}
OPENAI_FINAL: dict[str, Any] = {"role": "assistant", "content": "The answer is 5."}


def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a (int): The first integer.
        b (int): The second integer.

    Returns:
        int: The sum.
    """
    return a + b


def make_agent(model: Any) -> ChatAgent:
    return ChatAgent(system_message=SYSTEM_PROMPT, model=model, tools=[FunctionTool(add)])
