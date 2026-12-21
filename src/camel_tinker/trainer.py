"""LoRA training on Tinker with recorded conversations."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

import tinker
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights

from .dataset import Conversation
from .rendering import (
    ConversionError,
    conversation_to_checked_examples,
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

MIN_CHECKPOINT_TTL_SECONDS = 3600
"""The shortest checkpoint lifetime that Tinker accepts. tinker 0.43.0 documents one hour."""


class TokenBudgetExceeded(RuntimeError):
    """Training would send more tokens to Tinker than ``max_train_tokens`` permits."""


@dataclass(frozen=True)
class TrainConfig:
    """Settings for :func:`train`.

    Attributes:
        base_model: The Tinker base model to train, for example
            ``"Qwen/Qwen3.5-4B"``. It must be the base model that sampled the
            conversations.
        max_train_tokens: A hard limit on the tokens that the full run sends to
            the Tinker training API. The limit includes the forward-backward
            passes of each epoch and the validation forward passes. If the plan is
            more than the limit, training does not start.
        lora_rank: The LoRA rank of a new adapter. A run with ``resume_from`` does
            not use it. That run keeps the rank of the checkpoint.
        learning_rate: The highest Adam learning rate.
        epochs: The number of passes through the training conversations.
        batch_size: The number of examples in each optimizer step. Each trainable
            assistant turn is one example.
        validation_split: The fraction of the conversations that the run keeps for
            validation, in ``[0, 1)``. The split is by conversation. Thus, the
            turns of one conversation are all in the same part.
        renderer_name: The renderer. The default is the renderer that
            tinker-cookbook recommends for the base model. It must be the renderer
            that inference used.
        max_length: The run does not use examples that have more tokens than this.
            It does not cut them. Thus, the model does not learn truncated turns.
        lr_schedule: ``"linear"`` decreases the learning rate by the same quantity
            at each step. The rate goes from ``learning_rate`` at the first step
            to ``learning_rate / total_steps`` at the last step. ``"constant"``
            keeps the learning rate the same.
        loss_reduction: ``"mean"`` scales the weights of each example so that
            their sum is 1. This is the tinker-cookbook default for supervised
            learning. ``"none"`` adds the loss of all tokens.
        seed: The seed for the split, the sequence of the examples, and the LoRA
            initialization. A run with ``resume_from`` has no initialization. It
            starts from the weights of the checkpoint.
        checkpoint_name: The name of the saved sampler checkpoint and of the saved
            training state. The default is a name with the time.
        checkpoint_ttl_seconds: The lifetime of the saved checkpoint and of the
            saved training state, in seconds. The minimum is 3600, which is the
            minimum of Tinker. With ``None``, they do not expire.
        resume_from: The checkpoint to continue from. This is the ``sampler_path``
            or the ``state_path`` of an earlier :class:`TrainResult`. The run then
            trains the adapter of that checkpoint further. It does not make a new
            adapter. The checkpoint must come from ``base_model``. The optimizer
            starts new, because the run does not restore the optimizer state.
            With ``None``, the run trains a new adapter on the base model.
        save_state: Also save the training state when the run ends
            (``TrainResult.state_path``). The Tinker SDK documents the state path
            as the path to continue from. Tinker also accepted a sampler path when
            we tested it (2026-12-21). Thus, the default is off, because a state
            is one more stored checkpoint on Tinker.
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
    resume_from: str | None = None
    save_state: bool = False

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
        ttl = self.checkpoint_ttl_seconds
        if ttl is not None and ttl < MIN_CHECKPOINT_TTL_SECONDS:
            # Tinker would reject the value when the checkpoint is saved, after
            # the whole run is paid for.
            raise ValueError(
                f"checkpoint_ttl_seconds must be at least {MIN_CHECKPOINT_TTL_SECONDS}, got {ttl}"
            )
        if self.checkpoint_name is not None and not self.checkpoint_name.strip():
            raise ValueError("checkpoint_name must not be empty")
        if self.resume_from is not None and not self.resume_from.startswith("tinker://"):
            raise ValueError(f"resume_from must be a tinker:// path, got {self.resume_from!r}")


@dataclass(frozen=True)
class TrainingPlan:
    """The work and the cost of a training run, calculated without a call to Tinker.

    The token counts are model-input tokens. Tinker charges for training in this
    unit.

    ``num_exact_examples`` and ``num_prompt_mismatches`` compare the examples with
    inference. They count the examples that the run sends to Tinker (training and
    validation):

    * An example is exact if its prompt has the fingerprint that the native
      transport recorded for the call, and its turn is the sampled tokens.
    * A prompt mismatch tells you that the model would train on a prompt that it
      did not see. This is not an error if a dataset transform changed an earlier
      message.
    * An example that is in neither count has no data for a comparison. Its record
      has no fingerprint (the OpenAI transport), or the trainer rendered its turn
      again from text.

    ``resume_from`` is the checkpoint that the run continues from. It is ``None``
    for a new adapter on the base model.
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
    num_exact_examples: int = 0
    num_prompt_mismatches: int = 0
    resume_from: str | None = None

    @property
    def total_steps(self) -> int:
        """The number of optimizer steps in the full run."""
        return self.steps_per_epoch * self.epochs

    @property
    def planned_tokens(self) -> int:
        """The tokens that the run sends to the Tinker training API, with validation."""
        return self.epochs * (self.train_tokens_per_epoch + self.validation_tokens_per_epoch)

    @property
    def within_budget(self) -> bool:
        """``True`` if :attr:`planned_tokens` is not more than ``max_train_tokens``."""
        return self.planned_tokens <= self.max_train_tokens

    def summary(self) -> str:
        """Return one paragraph that describes the plan."""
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
            f"Renderer: {self.renderer_name}. Compared with inference: "
            f"{self.num_exact_examples} of "
            f"{self.num_train_examples + self.num_validation_examples} examples are exact, "
            f"{self.num_prompt_mismatches} have a different prompt."
            + (f" Continues from {self.resume_from}." if self.resume_from else "")
        )


@dataclass
class TrainResult:
    """The result of :func:`train`.

    Attributes:
        plan: The plan of the run.
        dry_run: ``True`` if the run sent nothing to Tinker.
        sampler_path: The ``tinker://`` path of the saved sampler checkpoint. Load
            it with :func:`camel_tinker.create_tinker_model`. It is ``None`` for a
            dry run.
        state_path: The ``tinker://`` path of the saved training state. It is
            ``None`` if the run did not have ``save_state``. To train this adapter
            further, give ``sampler_path`` or ``state_path`` to
            ``TrainConfig.resume_from``.
        base_model: The base model that the run trained.
        renderer_name: The renderer that the run used. Give it to
            ``create_tinker_model``.
        tokens_used: The tokens that the run sent to the Tinker training API.
        metrics: One entry for each optimizer step.
        validation: One entry for each epoch, if there is a validation split.
    """

    plan: TrainingPlan
    dry_run: bool
    sampler_path: str | None
    base_model: str
    renderer_name: str
    tokens_used: int = 0
    metrics: list[dict[str, float]] = field(default_factory=list)
    validation: list[dict[str, float]] = field(default_factory=list)
    state_path: str | None = None


class _ServiceClientLike(Protocol):
    def create_lora_training_client(self, base_model: str, rank: int = ..., **kwargs: Any) -> Any:
        """Return a future of a training client."""
        ...

    def create_training_client_from_state(self, path: str, **kwargs: Any) -> Any:
        """Return a future of a training client that has the weights at ``path``."""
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


@dataclass
class _Datums:
    """The examples of some conversations, prepared for Tinker, with the counts."""

    datums: list[tinker.Datum] = field(default_factory=list)
    skipped: int = 0
    exact: int = 0
    prompt_mismatches: int = 0


def _datums(
    conversations: Sequence[Conversation],
    renderer: Renderer,
    config: TrainConfig,
    renderer_name: str,
) -> _Datums:
    out = _Datums()
    for conversation in conversations:
        try:
            examples = conversation_to_checked_examples(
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
            out.skipped += conversation.num_trainable_turns
            continue
        for model_input, weights, exact in examples:
            if config.max_length is not None and model_input.length > config.max_length:
                out.skipped += 1
                continue
            datum = datum_from_model_input_weights(
                model_input, weights, reduction=config.loss_reduction
            )
            if not any(w > 0 for w in datum.loss_fn_inputs["weights"].data):
                out.skipped += 1
                continue
            out.datums.append(datum)
            out.exact += exact is True
            out.prompt_mismatches += exact is False
    if out.skipped:
        logger.warning("skipped %d examples (too long, unconvertible or without loss)", out.skipped)
    return out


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
    train = _datums(train_conversations, renderer, config, renderer_name)
    val = _datums(val_conversations, renderer, config, renderer_name)
    train_datums, val_datums = train.datums, val.datums
    if config.validation_split > 0 and not val_datums:
        logger.warning(
            "validation_split is %s, but there is no validation example: the split needs "
            "two or more conversations, and the held-out ones must give an example",
            config.validation_split,
        )
    mismatches = train.prompt_mismatches + val.prompt_mismatches
    if mismatches:
        logger.warning(
            "%d of %d examples have a prompt that differs from the prompt the model saw "
            "at inference. This is expected if a transform edited earlier messages. If "
            "not, the history was not rebuilt as the model saw it.",
            mismatches,
            len(train_datums) + len(val_datums),
        )
    plan = TrainingPlan(
        base_model=config.base_model,
        renderer_name=renderer_name,
        num_conversations=len(conversations),
        num_train_conversations=len(train_conversations),
        num_validation_conversations=len(val_conversations),
        num_train_examples=len(train_datums),
        num_validation_examples=len(val_datums),
        num_skipped_examples=train.skipped + val.skipped,
        train_tokens_per_epoch=_tokens(train_datums),
        trained_tokens_per_epoch=_trained_tokens(train_datums),
        validation_tokens_per_epoch=_tokens(val_datums),
        epochs=config.epochs,
        batch_size=config.batch_size,
        steps_per_epoch=math.ceil(len(train_datums) / config.batch_size),
        max_train_tokens=config.max_train_tokens,
        num_exact_examples=train.exact + val.exact,
        num_prompt_mismatches=mismatches,
        resume_from=config.resume_from,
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
    """Train a LoRA adapter on Tinker and return the new sampler checkpoint.

    The function renders the conversations with the renderer that the native
    transport uses at inference. Each trainable assistant turn becomes one example.
    The loss applies only to the tokens of that turn (see
    :func:`camel_tinker.rendering.conversation_to_examples`).

    A run trains a new adapter on the base model. To train an adapter further, give
    the ``sampler_path`` of its result to the next run (``config.resume_from``).

    Args:
        conversations: The output of :func:`camel_tinker.build_conversations`.
        config: The training settings, with the token limit.
        dry_run: Make the examples and report the counts without a call to Tinker.
            A dry run loads the tokenizer, which is a free download from the
            Hugging Face Hub. A dry run does not raise the errors below. Read
            ``plan.within_budget`` and ``plan.num_train_examples``.
        service_client: The Tinker service client to use. If you do not give one,
            the Tinker SDK makes one. The SDK reads the key from the
            ``TINKER_API_KEY`` environment variable. If the variable is not set,
            the SDK uses the credentials that its login stored.
        renderer: A renderer to use, so that the function does not load one. It
            must be the renderer that ``config.renderer_name`` names, or the
            recommended renderer.

    Returns:
        The plan and the metrics. If the run is not a dry run, the result also has
        the path of the sampler checkpoint. With ``config.save_state``, it also has
        the path of the training state.

    Raises:
        TokenBudgetExceeded: If the run would send more tokens than
            ``config.max_train_tokens``. The function raises it before a training
            call.
        ValueError: If there is no example to train on, or if Tinker reports a
            different base model for the checkpoint of ``config.resume_from``. The
            function raises it before a training call.
        Exception: If a Tinker call fails during training, the function raises
            that error without a change. Then it saves no checkpoint, and Tinker
            charges for the tokens that the run sent. If the error occurs when the
            function saves the training state (``config.save_state``), the sampler
            checkpoint exists already. The error then has a note with the path.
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
    training_client = _training_client(service, config)

    def spend(tokens: int) -> None:
        if result.tokens_used + tokens > config.max_train_tokens:
            raise TokenBudgetExceeded(
                f"next batch would bring the run to {result.tokens_used + tokens} tokens, "
                f"over the cap of {config.max_train_tokens}"
            )
        result.tokens_used += tokens

    try:
        _run(config, plan, result, training_client, train_datums, val_datums, spend)
    except Exception:
        logger.error(
            "training stopped after %d of %d steps and %d tokens; no checkpoint was saved",
            len(result.metrics),
            plan.total_steps,
            result.tokens_used,
        )
        raise

    name = config.checkpoint_name or "camel-tinker-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    saved = training_client.save_weights_for_sampler(
        name, ttl_seconds=config.checkpoint_ttl_seconds
    ).result()
    result.sampler_path = str(saved.path)
    logger.info("saved sampler checkpoint %s", result.sampler_path)
    if config.save_state:
        try:
            state = training_client.save_state(
                name, ttl_seconds=config.checkpoint_ttl_seconds
            ).result()
        except Exception as error:
            # The run is paid for and its sampler checkpoint exists: say where.
            error.add_note(
                f"The sampler checkpoint of this run is saved: {result.sampler_path}. "
                "The training state is not saved."
            )
            raise
        result.state_path = str(state.path)
        logger.info("saved training state %s", result.state_path)
    return result


def _training_client(
    service: _ServiceClientLike | tinker.ServiceClient, config: TrainConfig
) -> Any:
    """A new adapter on the base model, or the adapter of ``config.resume_from``."""
    if config.resume_from is None:
        return service.create_lora_training_client(
            base_model=config.base_model, rank=config.lora_rank, seed=config.seed
        ).result()

    client = service.create_training_client_from_state(config.resume_from).result()
    info = client.get_info()
    trained_from = info.model_data.model_name
    if not trained_from:
        logger.warning(
            "Tinker did not give the base model of %s; make sure that it is %s",
            config.resume_from,
            config.base_model,
        )
    elif trained_from != config.base_model:
        # The renderer comes from config.base_model: with another base model, the
        # tokens of the examples would not be the tokens of that model.
        raise ValueError(
            f"{config.resume_from} is a checkpoint of {trained_from}, but config.base_model "
            f"is {config.base_model}"
        )
    logger.info(
        "continuing from %s (base model %s, LoRA rank %s)",
        config.resume_from,
        trained_from,
        info.lora_rank,
    )
    if info.lora_rank is not None and info.lora_rank != config.lora_rank:
        logger.warning(
            "the run keeps the LoRA rank of the checkpoint (%s); lora_rank=%s is not used",
            info.lora_rank,
            config.lora_rank,
        )
    return client


def _run(
    config: TrainConfig,
    plan: TrainingPlan,
    result: TrainResult,
    training_client: Any,
    train_datums: Sequence[tinker.Datum],
    val_datums: Sequence[tinker.Datum],
    spend: Callable[[int], None],
) -> None:
    """Run each epoch. Add the metrics of each step to ``result``."""
    step = 0
    for epoch in range(config.epochs):
        order = list(train_datums)
        # A string seed keeps the orders of (seed 0, epoch 1) and (seed 1, epoch 0) apart.
        random.Random(f"{config.seed}:{epoch}").shuffle(order)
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
