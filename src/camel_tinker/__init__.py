"""Bridge between CAMEL-AI agents and Tinker LoRA fine-tuning.

* :func:`create_tinker_model` returns a CAMEL model backend for a Tinker base model
  or checkpoint, over the native SDK or Tinker's OpenAI-compatible endpoint.
* :class:`TrajectoryRecorder` records every request and response to JSONL.
* :func:`build_conversations` turns recordings into one conversation per agent
  per run.
* :func:`train` fine-tunes a LoRA adapter on Tinker and returns the new sampler
  checkpoint path.
"""

from .backend import Transport, create_tinker_model
from .dataset import (
    Conversation,
    MessageTransform,
    build_conversations,
    load_conversations,
    load_records,
    save_conversations,
)
from .recorder import TrajectoryRecorder
from .trainer import TokenBudgetExceeded, TrainConfig, TrainingPlan, TrainResult, train

__version__ = "0.2.0"

__all__ = [
    "Conversation",
    "MessageTransform",
    "TokenBudgetExceeded",
    "TrainConfig",
    "TrainResult",
    "TrainingPlan",
    "TrajectoryRecorder",
    "Transport",
    "__version__",
    "build_conversations",
    "create_tinker_model",
    "load_conversations",
    "load_records",
    "save_conversations",
    "train",
]
