import itertools
import logging
import math
from typing import Any

import pytest
import tinker
from tml_renderers import renderers as presets

from camel_tinker.backend import create_tinker_model
from camel_tinker.dataset import Conversation
from camel_tinker.rendering import renderer_config
from camel_tinker.trainer import TokenBudgetExceeded, TrainConfig, train

from .fakes import BASE_MODELS, FakeServiceClient, FakeTrainingClient, decode

TOOLS = [
    {
        "type": "function",
        "function": {"name": "add", "parameters": {"type": "object", "properties": {}}},
    }
]
# The default renderer of this model is the Qwen3 renderer that does not think.
BASE_MODEL = BASE_MODELS["qwen3_instruct"]
RENDERER_CONFIG = renderer_config(presets.Qwen3.instruct())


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
        "base_model": BASE_MODEL,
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
    result = train(conversations, cfg, service_client=service, **kwargs)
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
    assert plan.renderer_config == RENDERER_CONFIG
    assert "Renderer: Qwen3(strip_thinking_from_history=True, support_thinking=False" in (
        plan.summary()
    )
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
    assert (client.base_model, client.rank) == (BASE_MODEL, 4)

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
    assert result.renderer_config == RENDERER_CONFIG

    # The checkpoint loads through component 1 with the same renderer.
    loader = FakeServiceClient(["Hi.<|im_end|>"])
    model: Any = create_tinker_model(
        result.sampler_path,
        base_model=result.base_model,
        renderer=result.renderer_config,
        service_client=loader,  # type: ignore[arg-type]
    )
    assert loader.sampling_requests == [{"model_path": result.sampler_path, "base_model": None}]
    assert model._client.renderer_config == RENDERER_CONFIG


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
    assert dry.plan.num_train_examples == 2
    # The second example contains the first turn also. Thus, it is the longer one,
    # and the mean length is a limit between the two.
    limit = dry.plan.train_tokens_per_epoch // 2
    result, _ = run([conversation(0)], config(max_length=limit), dry_run=True)
    assert (result.plan.num_train_examples, result.plan.num_skipped_examples) == (1, 1)
    assert result.plan.train_tokens_per_epoch < limit < dry.plan.train_tokens_per_epoch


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
        {"resume_from": "round-1"},  # not a tinker:// path
    ],
)
def test_invalid_config(overrides: dict) -> None:
    with pytest.raises(ValueError):
        config(**overrides)


def test_the_default_renderer_is_the_default_of_the_base_model() -> None:
    result = train(
        [conversation(0)],
        TrainConfig(base_model="Qwen/Qwen3.5-4B", max_train_tokens=10_000),
        dry_run=True,
    )
    assert result.renderer_config == renderer_config(presets.Qwen35())
    assert result.plan.num_train_examples == 2


def test_the_config_accepts_a_renderer_or_its_config() -> None:
    renderer = presets.Qwen35.disable_thinking()
    for given in (renderer, renderer_config(renderer)):
        result = train([conversation(0)], config(renderer=given), dry_run=True)
        assert result.renderer_config == renderer_config(renderer)
        assert result.plan.renderer_config == renderer_config(renderer)


def test_a_renderer_name_is_refused_before_a_call_to_tinker() -> None:
    service = FakeServiceClient()
    with pytest.raises(TypeError, match="renderer names such as 'qwen3_instruct'"):
        train([conversation(0)], config(renderer="qwen3_instruct"), service_client=service)
    with pytest.raises(ValueError, match="has no default renderer"):
        train([conversation(0)], config(base_model="fake/model"), service_client=service)
    assert service.training_clients == []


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
        )
    assert service.training_clients[0].saved == []
    assert "training stopped after 2 of 6 steps" in caplog.text
    assert "no checkpoint was saved" in caplog.text


def test_examples_from_hand_written_conversations_have_nothing_to_compare_with() -> None:
    result, _ = run([conversation(0)], config(), dry_run=True)
    assert result.plan.num_train_examples == 2
    assert (result.plan.num_exact_examples, result.plan.num_prompt_mismatches) == (0, 0)
    assert "0 of 2 examples are exact, 0 have a different prompt" in result.plan.summary()


def test_by_default_a_run_saves_no_training_state() -> None:
    result, service = run([conversation(0)], config(checkpoint_name="round-1"))
    (client,) = service.training_clients
    assert client.saved_states == []
    assert result.state_path is None
    assert result.plan.resume_from is None
    assert "Continues from" not in result.plan.summary()


def test_a_run_can_save_its_training_state() -> None:
    cfg = config(checkpoint_name="round-1", checkpoint_ttl_seconds=7200, save_state=True)
    result, service = run([conversation(0)], cfg)
    (client,) = service.training_clients
    assert client.saved == [("round-1", 7200)]
    assert client.saved_states == [("round-1", 7200)]
    assert result.sampler_path == "tinker://fake-run/sampler_weights/round-1"
    assert result.state_path == "tinker://fake-run/weights/round-1"


@pytest.mark.parametrize("kind", ["sampler_path", "state_path"])
def test_a_run_continues_from_the_checkpoint_of_an_earlier_run(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    service = FakeServiceClient()
    first = train(
        [conversation(0), conversation(1)],
        config(checkpoint_name="round-1", save_state=True),
        service_client=service,
    )
    checkpoint = getattr(first, kind)

    caplog.set_level(logging.INFO, logger="camel_tinker.trainer")
    second = train(
        [conversation(2), conversation(3)],
        config(checkpoint_name="round-2", resume_from=checkpoint),
        service_client=service,
    )

    new, continued = service.training_clients
    assert new.loaded_from is None
    # The second run made no new adapter: it trained the adapter of the checkpoint.
    assert continued.loaded_from == checkpoint
    assert len(continued.forward_backward_calls) == second.plan.total_steps > 0
    assert len(new.forward_backward_calls) == first.plan.total_steps
    assert second.sampler_path == "tinker://fake-run/sampler_weights/round-2"
    assert second.plan.resume_from == checkpoint
    assert second.plan.summary().endswith(f"Continues from {checkpoint}.")
    assert f"continuing from {checkpoint} (base model {BASE_MODEL}, LoRA rank 4)" in caplog.text


def test_a_continued_run_keeps_the_rank_of_the_checkpoint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = FakeServiceClient()
    first = train([conversation(0)], config(lora_rank=4), service_client=service)

    with caplog.at_level(logging.WARNING, logger="camel_tinker.trainer"):
        train(
            [conversation(1)],
            config(lora_rank=32, resume_from=first.sampler_path),
            service_client=service,
        )

    assert service.training_clients[1].rank == 4
    assert "keeps the LoRA rank of the checkpoint (4); lora_rank=32 is not used" in caplog.text


def test_a_checkpoint_of_another_base_model_is_refused_before_training() -> None:
    service = FakeServiceClient()
    first = train([conversation(0)], config(), service_client=service)

    with pytest.raises(
        ValueError,
        match=rf"is a checkpoint of {BASE_MODEL}, but config.base_model is Qwen/Qwen3-8B",
    ):
        train(
            [conversation(1)],
            config(base_model=BASE_MODELS["qwen3"], resume_from=first.sampler_path),
            service_client=service,
        )

    refused = service.training_clients[1]
    assert refused.forward_backward_calls == []
    assert refused.saved == []


def test_a_dry_run_with_a_checkpoint_does_not_call_tinker() -> None:
    cfg = config(resume_from="tinker://some-run/sampler_weights/round-1")
    result, service = run([conversation(0)], cfg, dry_run=True)
    assert service.training_clients == []
    assert result.plan.resume_from == "tinker://some-run/sampler_weights/round-1"
    assert result.plan.summary().endswith(
        "Continues from tinker://some-run/sampler_weights/round-1."
    )


def test_a_checkpoint_that_tinker_does_not_have_stops_the_run_before_training() -> None:
    with pytest.raises(RuntimeError, match="no checkpoint at tinker://gone/weights/x"):
        run([conversation(0)], config(resume_from="tinker://gone/weights/x"))


def test_an_error_while_the_state_is_saved_names_the_saved_sampler_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(self: FakeTrainingClient, name: str, **kwargs: Any) -> None:
        raise RuntimeError("Tinker refused the state")

    monkeypatch.setattr(FakeTrainingClient, "save_state", refuse)
    service = FakeServiceClient()
    with pytest.raises(RuntimeError, match="Tinker refused the state") as raised:
        train(
            [conversation(0)],
            config(checkpoint_name="round-1", save_state=True),
            service_client=service,
        )

    # The run is paid for and its sampler checkpoint exists: the error says where.
    assert service.training_clients[0].saved == [("round-1", None)]
    (note,) = raised.value.__notes__
    assert "tinker://fake-run/sampler_weights/round-1" in note


def test_a_checkpoint_without_a_base_model_name_trains_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    service = FakeServiceClient()
    first = train([conversation(0)], config(), service_client=service)
    info = service.training_clients[0].get_info()
    info.model_data.model_name = None
    monkeypatch.setattr(FakeTrainingClient, "get_info", lambda self: info)

    with caplog.at_level(logging.WARNING, logger="camel_tinker.trainer"):
        second = train(
            [conversation(1)],
            config(resume_from=first.sampler_path),
            service_client=service,
        )

    assert "Tinker did not give the base model" in caplog.text
    assert second.sampler_path is not None
    assert len(service.training_clients[1].forward_backward_calls) == second.plan.total_steps
