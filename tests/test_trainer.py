import itertools
import logging
import math
from typing import Any

import pytest
import tinker

from camel_tinker import trainer as trainer_module
from camel_tinker.backend import create_tinker_model
from camel_tinker.dataset import Conversation
from camel_tinker.trainer import TokenBudgetExceeded, TrainConfig, train

from .fakes import FakeServiceClient, FakeTrainingClient, decode, fake_renderer

TOOLS = [
    {
        "type": "function",
        "function": {"name": "add", "parameters": {"type": "object", "properties": {}}},
    }
]
RENDERER = "qwen3_instruct"


def conversation(i: int) -> Conversation:
    return Conversation(
        run_id=f"run-{i}",
        agent_id="solver",
        tools=TOOLS,
        messages=[
            {"role": "system", "content": "You are a calculator."},
            {"role": "user", "content": f"What is {i}+1?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "add", "arguments": f'{{"a": {i}, "b": 1}}'},
                    }
                ],
            },
            {"role": "tool", "content": str(i + 1), "tool_call_id": "c1"},
            {"role": "assistant", "content": f"The answer is {i + 1}."},
        ],
    )


def config(**overrides: Any) -> TrainConfig:
    values: dict[str, Any] = {
        "base_model": "fake/qwen3",
        "renderer_name": RENDERER,
        "max_train_tokens": 1_000_000,
        "batch_size": 3,
        "lora_rank": 4,
    }
    values.update(overrides)
    return TrainConfig(**values)


@pytest.fixture(autouse=True)
def no_real_service_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not create a real Tinker ServiceClient")

    monkeypatch.setattr(tinker, "ServiceClient", refuse)


def run(conversations: list[Conversation], cfg: TrainConfig, **kwargs: Any):
    service = FakeServiceClient()
    result = train(
        conversations, cfg, service_client=service, renderer=fake_renderer(RENDERER), **kwargs
    )
    return result, service


def test_dry_run_reports_counts_without_calling_tinker() -> None:
    conversations = [conversation(i) for i in range(5)]
    result, service = run(conversations, config(), dry_run=True)
    plan = result.plan

    assert result.dry_run
    assert result.sampler_path is None
    assert service.training_clients == []
    assert plan.num_conversations == 5
    assert plan.num_train_examples == 10  # two assistant turns each
    assert plan.num_validation_examples == 0
    assert plan.steps_per_epoch == math.ceil(10 / 3)
    assert plan.renderer_name == RENDERER
    assert plan.train_tokens_per_epoch > plan.trained_tokens_per_epoch > 0
    assert plan.planned_tokens == plan.train_tokens_per_epoch
    assert plan.within_budget
    assert "10 train" in plan.summary()


def test_dry_run_reports_an_exceeded_budget_without_raising() -> None:
    result, _ = run([conversation(0)], config(max_train_tokens=10), dry_run=True)
    assert not result.plan.within_budget
    assert "OVER budget" in result.plan.summary()


def test_token_cap_stops_training_before_any_tinker_call() -> None:
    service = FakeServiceClient()
    with pytest.raises(TokenBudgetExceeded, match="over the cap"):
        train(
            [conversation(0)],
            config(max_train_tokens=10),
            service_client=service,
            renderer=fake_renderer(RENDERER),
        )
    # No training client was created, so nothing was spent.
    assert service.training_clients == []


def test_cap_counts_every_epoch() -> None:
    dry, _ = run([conversation(0)], config(), dry_run=True)
    per_epoch = dry.plan.train_tokens_per_epoch
    ok, _ = run([conversation(0)], config(epochs=2, max_train_tokens=2 * per_epoch))
    assert ok.tokens_used == 2 * per_epoch
    with pytest.raises(TokenBudgetExceeded):
        run([conversation(0)], config(epochs=3, max_train_tokens=2 * per_epoch))


def test_training_run_returns_a_sampler_path_that_loads() -> None:
    conversations = [conversation(i) for i in range(5)]
    result, service = run(conversations, config(epochs=2, checkpoint_name="round-1"))
    (client,) = service.training_clients
    assert (client.base_model, client.rank) == ("fake/qwen3", 4)

    steps = 2 * math.ceil(10 / 3)
    assert len(client.forward_backward_calls) == steps
    assert len(client.optim_calls) == steps
    assert [len(b) for b in client.forward_backward_calls[:4]] == [3, 3, 3, 1]
    rates = [p.learning_rate for p in client.optim_calls]
    assert rates[0] == pytest.approx(1e-4)
    assert all(a > b for a, b in itertools.pairwise(rates))  # linear decay
    assert len(result.metrics) == steps
    assert result.metrics[0]["train_nll"] == pytest.approx(0.5)
    assert result.tokens_used == result.plan.planned_tokens

    assert client.saved == [("round-1", None)]
    assert result.sampler_path == "tinker://fake-run/sampler_weights/round-1"
    assert result.renderer_name == RENDERER

    # The checkpoint loads through component 1 with the same renderer.
    loader = FakeServiceClient(["Hi.<|im_end|>"])
    model: Any = create_tinker_model(
        result.sampler_path,
        base_model=result.base_model,
        renderer_name=result.renderer_name,
        renderer=fake_renderer(RENDERER),
        service_client=loader,  # type: ignore[arg-type]
    )
    assert loader.sampling_requests == [{"model_path": result.sampler_path, "base_model": None}]
    assert model._client.renderer_name == RENDERER


def test_constant_schedule() -> None:
    _, service = run([conversation(i) for i in range(4)], config(lr_schedule="constant"))
    rates = {p.learning_rate for p in service.training_clients[0].optim_calls}
    assert rates == {1e-4}


def test_loss_is_on_assistant_tokens_only() -> None:
    _, service = run([conversation(7)], config(batch_size=8))
    (batch,) = service.training_clients[0].forward_backward_calls
    trained = []
    for datum in batch:
        targets = datum.loss_fn_inputs["target_tokens"].data
        weights = datum.loss_fn_inputs["weights"].data
        assert len(targets) == len(weights) == datum.model_input.length
        trained.append(decode([int(t) for t, w in zip(targets, weights, strict=True) if w > 0]))
        assert sum(weights) == pytest.approx(1.0)  # "mean" reduction
    assert sorted(trained) == [
        '<tool_call>\n{"name": "add", "arguments": {"a": 7, "b": 1}}\n</tool_call><|im_end|>',
        "The answer is 8.<|im_end|>",
    ]


def test_validation_split_holds_out_whole_conversations() -> None:
    conversations = [conversation(i) for i in range(10)]
    result, service = run(conversations, config(validation_split=0.2, epochs=2))
    plan = result.plan
    assert (plan.num_train_conversations, plan.num_validation_conversations) == (8, 2)
    assert (plan.num_train_examples, plan.num_validation_examples) == (16, 4)
    client = service.training_clients[0]
    assert sum(len(b) for b in client.forward_calls) == 2 * 4
    assert [v["epoch"] for v in result.validation] == [0, 1]
    assert result.tokens_used == plan.planned_tokens
    trained = {d.model_input.to_ints().__repr__() for b in client.forward_backward_calls for d in b}
    held = {d.model_input.to_ints().__repr__() for b in client.forward_calls for d in b}
    assert not trained & held


def test_max_length_skips_long_examples() -> None:
    dry, _ = run([conversation(0)], config(), dry_run=True)
    lengths_cap = 200
    result, _ = run([conversation(0)], config(max_length=lengths_cap), dry_run=True)
    assert result.plan.num_train_examples + result.plan.num_skipped_examples == 2
    assert result.plan.num_skipped_examples >= 1
    assert result.plan.train_tokens_per_epoch < dry.plan.train_tokens_per_epoch


def test_untrainable_turns_and_unconvertible_conversations_are_skipped() -> None:
    quiet = conversation(1)
    quiet.messages[2]["trainable"] = False
    broken = conversation(2)
    broken.messages[1]["content"] = [{"type": "image_url", "image_url": {"url": "x"}}]
    result, _ = run([quiet, broken], config(), dry_run=True)
    assert result.plan.num_train_examples == 1
    assert result.plan.num_skipped_examples == 2


def test_nothing_to_train_is_an_error() -> None:
    with pytest.raises(ValueError, match="no training examples"):
        run([], config())


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_train_tokens": 0},
        {"lora_rank": 0},
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"validation_split": 1.0},
        {"max_length": 1},
        {"lr_schedule": "cosine"},
        {"loss_reduction": "sum"},
        {"checkpoint_ttl_seconds": 600},  # Tinker's minimum is one hour
        {"checkpoint_name": " "},
    ],
)
def test_invalid_config(overrides: dict) -> None:
    with pytest.raises(ValueError):
        config(**overrides)


def test_default_renderer_comes_from_the_model_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[tuple[str, str | None]] = []

    def fake_load(base_model: str, renderer_name: str | None = None):
        loaded.append((base_model, renderer_name))
        return fake_renderer(RENDERER)

    monkeypatch.setattr(trainer_module, "load_renderer", fake_load)
    result = train(
        [conversation(0)],
        TrainConfig(base_model="Qwen/Qwen3-4B-Instruct-2507", max_train_tokens=10_000),
        dry_run=True,
    )
    assert result.renderer_name == "qwen3_instruct"
    assert loaded == [("Qwen/Qwen3-4B-Instruct-2507", "qwen3_instruct")]


def test_the_shortest_checkpoint_expiry_tinker_accepts_is_passed_on() -> None:
    _, service = run([conversation(0)], config(checkpoint_ttl_seconds=3600))
    assert service.training_clients[0].saved[0][1] == 3600


def order_of_examples(batch: list[tinker.Datum]) -> list[list[int]]:
    return [datum.model_input.to_ints() for datum in batch]


def test_each_seed_and_epoch_has_its_own_order() -> None:
    conversations = [conversation(i) for i in range(10)]
    _, first = run(conversations, config(seed=0, epochs=2, batch_size=100))
    _, second = run(conversations, config(seed=1, epochs=1, batch_size=100))
    seed_0_epoch_1 = order_of_examples(first.training_clients[0].forward_backward_calls[1])
    seed_1_epoch_0 = order_of_examples(second.training_clients[0].forward_backward_calls[0])
    assert sorted(seed_0_epoch_1) == sorted(seed_1_epoch_0)
    assert seed_0_epoch_1 != seed_1_epoch_0

    _, again = run(conversations, config(seed=0, epochs=2, batch_size=100))
    assert seed_0_epoch_1 == order_of_examples(again.training_clients[0].forward_backward_calls[1])


def test_a_validation_split_without_validation_examples_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        result, _ = run([conversation(0)], config(validation_split=0.5), dry_run=True)
    assert result.plan.num_validation_examples == 0
    assert "there is no validation example" in caplog.text


def test_an_error_of_tinker_during_training_is_raised_and_nothing_is_saved(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = FakeTrainingClient.forward_backward

    def fail_on_the_third_step(self: FakeTrainingClient, data: Any, loss_fn: str, **kwargs: Any):
        if len(self.forward_backward_calls) == 2:
            raise RuntimeError("tinker is not reachable")
        return original(self, data, loss_fn, **kwargs)

    monkeypatch.setattr(FakeTrainingClient, "forward_backward", fail_on_the_third_step)
    service = FakeServiceClient()
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="not reachable"):
        train(
            [conversation(i) for i in range(6)],
            config(batch_size=2),
            service_client=service,
            renderer=fake_renderer(RENDERER),
        )
    assert service.training_clients[0].saved == []
    assert "training stopped after 2 of 6 steps" in caplog.text
    assert "no checkpoint was saved" in caplog.text


def test_examples_from_hand_written_conversations_have_nothing_to_compare_with() -> None:
    result, _ = run([conversation(0)], config(), dry_run=True)
    assert result.plan.num_train_examples == 2
    assert (result.plan.num_exact_examples, result.plan.num_prompt_mismatches) == (0, 0)
    assert "0 of 2 examples are exact, 0 have a different prompt" in result.plan.summary()
