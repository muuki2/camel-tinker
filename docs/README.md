# camel-tinker documentation

Read the [README](../README.md) of the project first. It has the installation
and a quickstart. The pages that follow give the details.

## Guides

| Page | Contents |
| --- | --- |
| [Transports](transports.md) | The two methods to connect to Tinker, and how to select one. |
| [Record trajectories](recording.md) | The fields of a record, and how to identify the agents. |
| [Make a dataset](dataset.md) | How `build_conversations` makes conversations from the records. |
| [Train](training.md) | How `train` operates, the limit on training tokens, and how to continue from a checkpoint. |
| [Limitations](limitations.md) | What camel-tinker does not do, and the known differences between inference and training. |
| [Development](development.md) | The checks, the offline tests, and the live tests. |

## Reference

| Page | Contents |
| --- | --- |
| [API notes](api-notes.md) | The parts of CAMEL, the Tinker SDK, tinker-cookbook, and tml-renderers that camel-tinker uses. This page also has the results of the live tests. |
| [Changelog](../CHANGELOG.md) | The changes in each version, and the known issues. |

## Terms

The documentation uses these terms:

- **Trajectory**: the model calls of an agent in a run, in their sequence.
- **Run**: one execution of your agents, for example one episode.
- **Turn**: one response from the model to one request.
- **Record**: one line in the JSONL file. One record is one model call.
- **Transport**: the method that the backend uses to connect to Tinker.
- **Adapter**: the LoRA weights that Tinker trains for a base model.
- **Checkpoint**: a LoRA sampler checkpoint on Tinker. It is a saved adapter.
  Its path starts with `tinker://`.
- **Renderer**: the object of the `tml-renderers` package that changes messages
  into the tokens of one model family, and tokens into messages. A renderer
  contains its tokenizer.
- **Renderer config**: the settings of a renderer as a dict, for example
  `{"renderer": "Qwen35", "enable_thinking": true, ...}`. JSON can contain it.
  The records contain it, and `renderer=` accepts it.
