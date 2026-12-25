# Contributing

Thank you for your help with camel-tinker. This file tells you how to report a
problem and how to send a change.

## Report a problem

Open an issue at <https://github.com/muuki2/camel-tinker/issues>. Include this
data:

- The versions of camel-tinker, camel-ai, tinker, tinker-cookbook, and
  tml-renderers.
- The transport (`"native"` or `"openai"`), the base model, and the renderer.
- The smallest program that shows the problem.
- The full error message.

Do not include an API key. Remove private data from trajectory records before
you attach them.

For a security problem, do not open an issue. See [SECURITY.md](SECURITY.md).

## Send a change

1. Install the package with the development tools:

   ```bash
   pip install -e ".[dev]"
   ```

2. Make the change. Add a test that fails without the change.
3. Run the checks:

   ```bash
   ruff check . && ruff format --check . && mypy && pytest
   ```

4. Open a pull request. Tell us what the change does and why it is necessary.

These rules apply to all changes:

- The offline tests must not connect to the network. Use the fake clients in
  `tests/fakes.py`. CI stops a test that connects to the network.
- Do not run the live tests in CI. They cost money. If your change affects the
  calls to Tinker, run `tests/test_live.py` yourself and give the result in the
  pull request.
- Training must show the model the prompt that it saw at inference, then the
  tokens that it sampled. If your change affects rendering, the recorder, or
  the dataset, add a case to `tests/test_render_match.py`.
- camel-tinker is general. Do not add code for one specific training method.
- Add new dependencies only if they are necessary. Give the reason in the pull
  request.
- If you use a dependency API in a new way, add it to `docs/api-notes.md`.
- Add important changes to `CHANGELOG.md`.

## Documentation style

The documents and the docstrings use simplified technical English:

- Write short sentences in the active voice.
- Give one instruction in each sentence.
- Use one word for one meaning. The
  [documentation index](docs/README.md#terms) has a list of terms.
- Put a condition before its instruction.
- Use a list for three or more items.
