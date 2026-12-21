"""Offline stand-ins for the tokenizer, the Tinker clients and the OpenAI client."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Generic, TypeVar

import numpy as np
import tinker
from openai.types.chat import ChatCompletion
from tinker_cookbook.renderers import Renderer, get_renderer
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

T = TypeVar("T")

QWEN_SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
QWEN_ADDED_TOKENS = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]


@cache
def fake_qwen_tokenizer() -> Any:
    """A byte-level tokenizer with Qwen's chat tokens, built without any download.

    Every byte is one token, and the chat-template markers are single tokens, so the
    real tinker-cookbook Qwen3 renderers work with it unchanged.
    """
    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, name_or_path="fake/qwen3")
    tokenizer.add_special_tokens({"additional_special_tokens": QWEN_SPECIAL_TOKENS})
    tokenizer.add_tokens(QWEN_ADDED_TOKENS)
    return tokenizer


def fake_renderer(name: str = "qwen3") -> Renderer:
    """A real tinker-cookbook renderer backed by :func:`fake_qwen_tokenizer`."""
    return get_renderer(name, fake_qwen_tokenizer(), model_name="fake/qwen3")


def encode(text: str) -> list[int]:
    return list(fake_qwen_tokenizer().encode(text, add_special_tokens=False))


def decode(tokens: Sequence[int]) -> str:
    return str(fake_qwen_tokenizer().decode(list(tokens)))


class FakeFuture(Generic[T]):
    """Resolves immediately; supports both ``.result()`` and ``await``."""

    def __init__(self, value: T) -> None:
        self._value = value

    def result(self, timeout: float | None = None) -> T:
        return self._value

    async def result_async(self, timeout: float | None = None) -> T:
        await asyncio.sleep(0)
        return self._value

    def __await__(self) -> Generator[Any, None, T]:
        return self.result_async().__await__()


@dataclass
class SampleCall:
    prompt: tinker.ModelInput
    num_samples: int
    sampling_params: tinker.SamplingParams


class FakeSamplingClient:
    """Returns scripted completions and remembers every prompt it was given.

    Each script entry is the text the model "generates" (it is tokenized with the
    fake tokenizer), or a list of token ids.
    """

    def __init__(self, script: Sequence[str | list[int]], *, stop_reason: str = "stop") -> None:
        self._script = list(script)
        self._stop_reason = stop_reason
        self.calls: list[SampleCall] = []

    def _next(self) -> list[int]:
        if not self._script:
            raise AssertionError("FakeSamplingClient script exhausted")
        item = self._script.pop(0)
        return encode(item) if isinstance(item, str) else list(item)

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
        **_: Any,
    ) -> FakeFuture[tinker.SampleResponse]:
        self.calls.append(SampleCall(prompt, num_samples, sampling_params))
        sequences = [
            tinker.SampledSequence(
                stop_reason=self._stop_reason,  # type: ignore[arg-type]
                sequence_id=f"seq-{len(self.calls)}-{i}",
                tokens_np=np.asarray(self._next(), dtype=np.int32),
            )
            for i in range(num_samples)
        ]
        return FakeFuture(tinker.SampleResponse(sequences=sequences))

    def get_base_model(self) -> str:
        return "fake/qwen3"


@dataclass
class _FwdBwdOutput:
    loss_fn_outputs: list[dict[str, tinker.TensorData]]
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class _OptimOutput:
    metrics: dict[str, float] | None = None


@dataclass
class _SaveOutput:
    path: str


@dataclass
class _ModelData:
    model_name: str | None


@dataclass
class _Info:
    """The part of ``tinker.types.GetInfoResponse`` that the trainer reads."""

    model_data: _ModelData
    lora_rank: int | None


class FakeTrainingClient:
    """Records every training call and returns plausible outputs."""

    def __init__(
        self,
        base_model: str,
        rank: int,
        *,
        loaded_from: str | None = None,
        states: dict[str, FakeTrainingClient] | None = None,
    ) -> None:
        self.base_model = base_model
        self.rank = rank
        self.loaded_from = loaded_from
        self.forward_backward_calls: list[list[tinker.Datum]] = []
        self.forward_calls: list[list[tinker.Datum]] = []
        self.optim_calls: list[tinker.AdamParams] = []
        self.saved: list[tuple[str, int | None]] = []
        self.saved_states: list[tuple[str, int | None]] = []
        self._states = states if states is not None else {}

    @staticmethod
    def _outputs(data: list[tinker.Datum]) -> _FwdBwdOutput:
        outputs = []
        for datum in data:
            n = len(datum.loss_fn_inputs["target_tokens"].data)
            outputs.append(
                {"logprobs": tinker.TensorData(data=[-0.5] * n, dtype="float32", shape=[n])}
            )
        return _FwdBwdOutput(loss_fn_outputs=outputs)

    def forward_backward(
        self, data: list[tinker.Datum], loss_fn: str, **_: Any
    ) -> FakeFuture[_FwdBwdOutput]:
        assert loss_fn == "cross_entropy"
        self.forward_backward_calls.append(list(data))
        return FakeFuture(self._outputs(data))

    def forward(
        self, data: list[tinker.Datum], loss_fn: str, **_: Any
    ) -> FakeFuture[_FwdBwdOutput]:
        assert loss_fn == "cross_entropy"
        self.forward_calls.append(list(data))
        return FakeFuture(self._outputs(data))

    def optim_step(self, params: tinker.AdamParams) -> FakeFuture[_OptimOutput]:
        self.optim_calls.append(params)
        return FakeFuture(_OptimOutput())

    def save_weights_for_sampler(
        self, name: str, ttl_seconds: int | None = None, **_: Any
    ) -> FakeFuture[_SaveOutput]:
        self.saved.append((name, ttl_seconds))
        path = f"tinker://fake-run/sampler_weights/{name}"
        self._states[path] = self  # Tinker also makes a training client from this path.
        return FakeFuture(_SaveOutput(path=path))

    def save_state(
        self, name: str, ttl_seconds: int | None = None, **_: Any
    ) -> FakeFuture[_SaveOutput]:
        self.saved_states.append((name, ttl_seconds))
        path = f"tinker://fake-run/weights/{name}"
        self._states[path] = self
        return FakeFuture(_SaveOutput(path=path))

    def get_info(self) -> _Info:
        return _Info(model_data=_ModelData(model_name=self.base_model), lora_rank=self.rank)


class FakeServiceClient:
    def __init__(self, sampling_script: Sequence[str | list[int]] = ()) -> None:
        self.training_clients: list[FakeTrainingClient] = []
        self.sampling_requests: list[dict[str, str | None]] = []
        self.states: dict[str, FakeTrainingClient] = {}
        self._sampling_script = list(sampling_script)

    def create_sampling_client(
        self, model_path: str | None = None, base_model: str | None = None, **_: Any
    ) -> FakeFuture[FakeSamplingClient]:
        self.sampling_requests.append({"model_path": model_path, "base_model": base_model})
        return FakeFuture(FakeSamplingClient(self._sampling_script))

    def create_lora_training_client(
        self, base_model: str, rank: int = 32, **_: Any
    ) -> FakeFuture[FakeTrainingClient]:
        client = FakeTrainingClient(base_model, rank, states=self.states)
        self.training_clients.append(client)
        return FakeFuture(client)

    def create_training_client_from_state(
        self, path: str, **_: Any
    ) -> FakeFuture[FakeTrainingClient]:
        """A client with the base model and the rank of the client that saved ``path``."""
        if path not in self.states:
            raise RuntimeError(f"no checkpoint at {path}")
        source = self.states[path]
        client = FakeTrainingClient(
            source.base_model, source.rank, loaded_from=path, states=self.states
        )
        self.training_clients.append(client)
        return FakeFuture(client)


def chat_completion(message: dict[str, Any], *, model: str = "fake") -> ChatCompletion:
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    return ChatCompletion.model_validate(
        {
            "id": f"chatcmpl-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
    )


class _ScriptedCompletions:
    def __init__(self, owner: ScriptedOpenAI) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> ChatCompletion:
        return self._owner._respond(kwargs)

    def parse(self, **kwargs: Any) -> ChatCompletion:
        return self._owner._respond(kwargs)


class _AsyncScriptedCompletions:
    def __init__(self, owner: ScriptedOpenAI) -> None:
        self._owner = owner

    async def create(self, **kwargs: Any) -> ChatCompletion:
        await asyncio.sleep(0)
        return self._owner._respond(kwargs)


class _Chat:
    def __init__(self, completions: Any) -> None:
        self.completions = completions


class ScriptedOpenAI:
    """An OpenAI-client-shaped object that answers from a script.

    Script entries are assistant messages in OpenAI format, or callables that take
    the request kwargs and return one.
    """

    def __init__(
        self,
        script: Sequence[dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]],
        *,
        is_async: bool = False,
        **init_kwargs: Any,
    ) -> None:
        self._script = list(script)
        self.requests: list[dict[str, Any]] = []
        self.init_kwargs = init_kwargs
        completions = _AsyncScriptedCompletions(self) if is_async else _ScriptedCompletions(self)
        self.chat = _Chat(completions)

    def _respond(self, kwargs: dict[str, Any]) -> ChatCompletion:
        self.requests.append(kwargs)
        if not self._script:
            raise AssertionError("ScriptedOpenAI script exhausted")
        item = self._script.pop(0)
        message = item(kwargs) if callable(item) else item
        return chat_completion(message, model=str(kwargs.get("model", "fake")))
