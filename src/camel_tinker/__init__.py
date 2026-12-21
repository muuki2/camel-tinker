"""Connect CAMEL-AI agents to Tinker LoRA training.

The package has these main parts:

* :func:`create_tinker_model` gives a CAMEL model backend for a Tinker base model
  or a Tinker checkpoint. The backend uses the Tinker SDK or the Tinker
  OpenAI-compatible endpoint.
* :class:`TrajectoryRecorder` writes each request and each response to a JSONL
  file.
* :func:`build_conversations` makes one conversation for each agent in each run
  from the records.
* :func:`train` trains a LoRA adapter on Tinker and gives the path of the new
  sampler checkpoint.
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

__version__ = "0.2.1"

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
