"""Bridge between CAMEL-AI agents and Tinker LoRA fine-tuning.

* :func:`create_tinker_model` returns a CAMEL model backend for a Tinker base model
  or checkpoint, over the native SDK or Tinker's OpenAI-compatible endpoint.
* :class:`TrajectoryRecorder` records every request and response to JSONL.
"""

from .backend import Transport, create_tinker_model
from .recorder import TrajectoryRecorder

__version__ = "0.1.0"

__all__ = [
    "TrajectoryRecorder",
    "Transport",
    "__version__",
    "create_tinker_model",
]
