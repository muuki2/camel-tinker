"""LoRA fine-tuning on Tinker from recorded conversations."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

import tinker
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights

from .dataset import Conversation
from .rendering import (
    ConversionError,
    conversation_to_examples,
    load_renderer,
    resolve_renderer_name,
)

__all__ = [
    "TokenBudgetExceeded",
    "TrainConfig",
    "TrainResult",
    "TrainingPlan",
    "train",
]

logger = logging.getLogger(__name__)


class TokenBudgetExceeded(RuntimeError):
    """Training would send more tokens to Tinker than ``max_train_tokens`` allows."""


@dataclass(frozen=True)
class TrainConfig:
    """Settings for :func:`train`.

    Attributes:
        base_model: Tinker base model to fine-tune, for example ``"Qwen/Qwen3-8B"``.
            Must be the base model the conversations were sampled from.
        max_train_tokens: Hard cap on tokens sent to Tinker's training API in the
            whole run: every epoch's forward-backward passes plus validation
            forward passes. Training refuses to start if the plan exceeds it.
        lora_rank: LoRA rank.
        learning_rate: Peak Adam learning rate.
        epochs: Passes over the training conversations.
        batch_size: Examples per optimizer step. Each trainable assistant turn
            is one example.
        validation_split: Fraction of conversations held out for validation,
            in ``[0, 1)``. Split by conversation, so turns of one conversation
            never land on both sides.
        renderer_name: Renderer; defaults to the one recommended for the base
            model. Must match the renderer used at inference.
        max_length: Skip examples longer than this many tokens. Long examples
            are skipped rather than truncated, so the model never learns cut-off
            turns.
        lr_schedule: ``"linear"`` decays to zero over the run; ``"constant"``
            keeps the learning rate fixed.
        loss_reduction: ``"mean"`` normalizes each example's weights to sum to 1
            (tinker-cookbook's default for supervised learning); ``"none"`` sums
            the loss over tokens.
        seed: Seed for the split, shuffling and LoRA initialization.
        checkpoint_name: Name of the saved sampler checkpoint; defaults to a
            timestamped name.
        checkpoint_ttl_seconds: Expiry of the saved checkpoint; ``None`` keeps it.
    """

    base_model: str
    max_train_tokens: int
    lora_rank: int = 32
    learning_rate: float = 1e-4
    epochs: int = 1
    batch_size: int = 8
    validation_split: float = 0.0
    renderer_name: str | None = None
    max_length: int | None = None
    lr_schedule: Literal["linear", "constant"] = "linear"
    loss_reduction: Literal["mean", "none"] = "mean"
    seed: int = 0
    checkpoint_name: str | None = None
    checkpoint_ttl_seconds: int | None = None

    def __post_init__(self) -> None:
        positive = {
            "max_train_tokens": self.max_train_tokens,
            "lora_rank": self.lora_rank,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not self.learning_rate > 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if not 0 <= self.validation_split < 1:
            raise ValueError(f"validation_split must be in [0, 1), got {self.validation_split}")
        if self.max_length is not None and self.max_length <= 1:
            raise ValueError(f"max_length must be greater than 1, got {self.max_length}")
        if self.lr_schedule not in ("linear", "constant"):
            raise ValueError(f"unknown lr_schedule {self.lr_schedule!r}")
        if self.loss_reduction not in ("mean", "none"):
            raise ValueError(f"unknown loss_reduction {self.loss_reduction!r}")


@dataclass(frozen=True)
class TrainingPlan:
    """What a training run will do and cost, computed without calling Tinker.

    Token counts are model-input tokens, the unit Tinker bills for training.
    """

    base_model: str
    renderer_name: str
    num_conversations: int
    num_train_conversations: int
    num_validation_conversations: int
    num_train_examples: int
    num_validation_examples: int
    num_skipped_examples: int
    train_tokens_per_epoch: int
    trained_tokens_per_epoch: int
    validation_tokens_per_epoch: int
    epochs: int
    batch_size: int
    steps_per_epoch: int
    max_train_tokens: int

    @property
    def total_steps(self) -> int:
        """Optimizer steps over the whole run."""
        return self.steps_per_epoch * self.epochs

    @property
    def planned_tokens(self) -> int:
        """Tokens the run sends to Tinker's training API, validation included."""
        return self.epochs * (self.train_tokens_per_epoch + self.validation_tokens_per_epoch)

    @property
    def within_budget(self) -> bool:
        """Whether :attr:`planned_tokens` fits in ``max_train_tokens``."""
        return self.planned_tokens <= self.max_train_tokens

    def summary(self) -> str:
        """One human-readable paragraph describing the plan."""
        return (
            f"{self.num_conversations} conversations "
            f"({self.num_train_conversations} train, {self.num_validation_conversations} "
            f"validation) -> {self.num_train_examples} train and "
            f"{self.num_validation_examples} validation examples "
            f"({self.num_skipped_examples} skipped). Per epoch: "
            f"{self.train_tokens_per_epoch} train tokens ({self.trained_tokens_per_epoch} with "
            f"loss), {self.validation_tokens_per_epoch} validation tokens. "
            f"{self.epochs} epoch(s) x {self.steps_per_epoch} step(s) of up to "
            f"{self.batch_size} examples = {self.planned_tokens} tokens; cap "
            f"{self.max_train_tokens} ({'within' if self.within_budget else 'OVER'} budget). "
            f"Renderer: {self.renderer_name}."
        )


@dataclass
class TrainResult:
    """Outcome of :func:`train`.

    Attributes:
        plan: The plan the run followed.
        dry_run: ``True`` if nothing was sent to Tinker.
        sampler_path: ``tinker://`` path of the saved sampler checkpoint; load it
            with :func:`camel_tinker.create_tinker_model`. ``None`` for a dry run.
        base_model: The base model that was fine-tuned.
        renderer_name: The renderer used; pass it to ``create_tinker_model``.
        tokens_used: Tokens sent to Tinker's training API.
        metrics: One entry per optimizer step.
        validation: One entry per epoch, when there is a validation split.
    """

    plan: TrainingPlan
    dry_run: bool
    sampler_path: str | None
    base_model: str
    renderer_name: str
    tokens_used: int = 0
    metrics: list[dict[str, float]] = field(default_factory=list)
    validation: list[dict[str, float]] = field(default_factory=list)


class _ServiceClientLike(Protocol):
    def create_lora_training_client(self, base_model: str, rank: int = ..., **kwargs: Any) -> Any:
        """Return a future of a training client."""
        ...


def _split(
    conversations: Sequence[Conversation], fraction: float, seed: int
) -> tuple[list[Conversation], list[Conversation]]:
    if fraction == 0 or len(conversations) < 2:
        return list(conversations), []
    order = list(range(len(conversations)))
    random.Random(seed).shuffle(order)
    n_val = min(max(1, round(len(conversations) * fraction)), len(conversations) - 1)
    val = {order[i] for i in range(n_val)}
    train = [c for i, c in enumerate(conversations) if i not in val]
    held = [c for i, c in enumerate(conversations) if i in val]
    return train, held


def _datums(
    conversations: Sequence[Conversation],
    renderer: Renderer,
    config: TrainConfig,
    renderer_name: str,
) -> tuple[list[tinker.Datum], int]:
    datums: list[tinker.Datum] = []
    skipped = 0
    for conversation in conversations:
        try:
            examples = conversation_to_examples(
                conversation.messages,
                conversation.tools,
                renderer,
                base_model=config.base_model,
                renderer_name=renderer_name,
            )
        except ConversionError as exc:
            logger.warning(
                "skipping run %r agent %r: %s", conversation.run_id, conversation.agent_id, exc
            )
            skipped += conversation.num_trainable_turns
            continue
        for model_input, weights in examples:
            if config.max_length is not None and model_input.length > config.max_length:
                skipped += 1
                continue
            datum = datum_from_model_input_weights(
                model_input, weights, reduction=config.loss_reduction
            )
            if not any(w > 0 for w in datum.loss_fn_inputs["weights"].data):
                skipped += 1
                continue
            datums.append(datum)
    if skipped:
        logger.warning("skipped %d examples (too long, unconvertible or without loss)", skipped)
    return datums, skipped


def _tokens(datums: Iterable[tinker.Datum]) -> int:
    return sum(d.model_input.length for d in datums)


def _trained_tokens(datums: Iterable[tinker.Datum]) -> int:
    return sum(sum(1 for w in d.loss_fn_inputs["weights"].data if w > 0) for d in datums)


def _prepare(
    conversations: Sequence[Conversation], config: TrainConfig, renderer: Renderer | None
) -> tuple[TrainingPlan, list[tinker.Datum], list[tinker.Datum]]:
    renderer_name = resolve_renderer_name(config.base_model, config.renderer_name)
    if renderer is None:
        renderer = load_renderer(config.base_model, renderer_name)
    train_conversations, val_conversations = _split(
        conversations, config.validation_split, config.seed
    )
    train_datums, skipped_train = _datums(train_conversations, renderer, config, renderer_name)
    val_datums, skipped_val = _datums(val_conversations, renderer, config, renderer_name)
    plan = TrainingPlan(
        base_model=config.base_model,
        renderer_name=renderer_name,
        num_conversations=len(conversations),
        num_train_conversations=len(train_conversations),
        num_validation_conversations=len(val_conversations),
        num_train_examples=len(train_datums),
        num_validation_examples=len(val_datums),
        num_skipped_examples=skipped_train + skipped_val,
        train_tokens_per_epoch=_tokens(train_datums),
        trained_tokens_per_epoch=_trained_tokens(train_datums),
        validation_tokens_per_epoch=_tokens(val_datums),
        epochs=config.epochs,
        batch_size=config.batch_size,
        steps_per_epoch=math.ceil(len(train_datums) / config.batch_size),
        max_train_tokens=config.max_train_tokens,
    )
    return plan, train_datums, val_datums


def _batches(datums: Sequence[tinker.Datum], size: int) -> list[list[tinker.Datum]]:
    return [list(datums[i : i + size]) for i in range(0, len(datums), size)]


def train(
    conversations: Iterable[Conversation],
    config: TrainConfig,
    *,
    dry_run: bool = False,
    service_client: _ServiceClientLike | None = None,
    renderer: Renderer | None = None,
) -> TrainResult:
    """Fine-tune a LoRA adapter on Tinker and return the new sampler checkpoint.

    Conversations are rendered with the same renderer the native transport uses
    at inference. Every trainable assistant turn becomes one example whose loss
    covers only that turn's tokens (see
    :func:`camel_tinker.rendering.conversation_to_examples`).

    Args:
        conversations: Output of :func:`camel_tinker.build_conversations`.
        config: Training settings, including the token cap.
        dry_run: Build the examples and report counts without calling Tinker.
            Loads the tokenizer (a free download from the Hugging Face Hub).
        service_client: Tinker service client to use; created from the
            ``TINKER_API_KEY`` environment variable when omitted.
        renderer: Renderer to use instead of loading one; it must be the
            renderer named by ``config.renderer_name`` (or the recommended one).

    Returns:
        The plan, metrics and, unless ``dry_run``, the sampler checkpoint path.

    Raises:
        TokenBudgetExceeded: If the run would exceed ``config.max_train_tokens``.
            Raised before any training call.
        ValueError: If there is nothing to train on.
    """
    conversation_list = list(conversations)
    plan, train_datums, val_datums = _prepare(conversation_list, config, renderer)
    logger.info("training plan: %s", plan.summary())
    result = TrainResult(
        plan=plan,
        dry_run=dry_run,
        sampler_path=None,
        base_model=config.base_model,
        renderer_name=plan.renderer_name,
    )
    if dry_run:
        return result
    if not train_datums:
        raise ValueError("no training examples; check the conversations and max_length")
    if not plan.within_budget:
        raise TokenBudgetExceeded(
            f"training would send {plan.planned_tokens} tokens to Tinker, over the cap of "
            f"{config.max_train_tokens}; reduce the data or epochs, or raise max_train_tokens"
        )

    service = service_client if service_client is not None else tinker.ServiceClient()
    training_client = service.create_lora_training_client(
        base_model=config.base_model, rank=config.lora_rank, seed=config.seed
    ).result()

    def spend(tokens: int) -> None:
        if result.tokens_used + tokens > config.max_train_tokens:
            raise TokenBudgetExceeded(
                f"next batch would bring the run to {result.tokens_used + tokens} tokens, "
                f"over the cap of {config.max_train_tokens}"
            )
        result.tokens_used += tokens

    step = 0
    for epoch in range(config.epochs):
        order = list(train_datums)
        random.Random(config.seed + epoch).shuffle(order)
        for batch in _batches(order, config.batch_size):
            spend(_tokens(batch))
            progress = step / plan.total_steps
            lr = config.learning_rate * (1 - progress if config.lr_schedule == "linear" else 1)
            fwd_bwd = training_client.forward_backward(batch, "cross_entropy")
            optim = training_client.optim_step(
                tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
            )
            outputs = fwd_bwd.result()
            optim.result()
            nll = compute_mean_nll(
                [o["logprobs"] for o in outputs.loss_fn_outputs],
                [d.loss_fn_inputs["weights"] for d in batch],
            )
            result.metrics.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "learning_rate": lr,
                    "train_nll": nll,
                    "num_examples": len(batch),
                    "num_tokens": _tokens(batch),
                }
            )
            logger.info("epoch %d step %d: train_nll=%.4f lr=%.2e", epoch, step, nll, lr)
            step += 1

        if val_datums:
            logprobs: list[tinker.TensorData] = []
            weights: list[tinker.TensorData] = []
            for batch in _batches(val_datums, config.batch_size):
                spend(_tokens(batch))
                outputs = training_client.forward(batch, "cross_entropy").result()
                logprobs.extend(o["logprobs"] for o in outputs.loss_fn_outputs)
                weights.extend(d.loss_fn_inputs["weights"] for d in batch)
            val_nll = compute_mean_nll(logprobs, weights)
            result.validation.append({"epoch": epoch, "validation_nll": val_nll})
            logger.info("epoch %d: validation_nll=%.4f", epoch, val_nll)

    name = config.checkpoint_name or "camel-tinker-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    saved = training_client.save_weights_for_sampler(
        name, ttl_seconds=config.checkpoint_ttl_seconds
    ).result()
    result.sampler_path = str(saved.path)
    logger.info("saved sampler checkpoint %s", result.sampler_path)
    return result
