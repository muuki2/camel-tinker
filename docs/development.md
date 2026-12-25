# Development

This page is a part of the [camel-tinker documentation](README.md).

This page tells you how to run the checks and the tests.

1. Install the package with the development tools:

   ```bash
   pip install -e ".[dev]"
   ```

   To install only the package from a local copy, use `pip install -e .`.

2. Run the checks:

   ```bash
   ruff check . && ruff format --check . && mypy && pytest
   ```

The unit tests and the integration tests do not use the network. Fake objects
replace the Tinker clients and the OpenAI client. The tests use the real
renderers of `tml-renderers`. Each renderer contains its real tokenizer. Thus,
the tests need no download. CI runs the same checks without secrets. In CI,
the tests cannot connect to the network.

A deprecation warning for the code of camel-tinker or for the tests is an
error in the tests. tinker-cookbook removes a deprecated name one minor version
after it starts to warn. Thus, the tests fail before the name is removed. CI
also runs each week, to find a new version of a dependency that breaks the
package.

## Run the checks in Docker

The `Dockerfile` makes a clean Linux environment with the newest versions of
the dependencies. Use it to run the checks apart from your local environment:

```bash
docker build -t camel-tinker-test .
docker run --rm --network none camel-tinker-test
```

The container runs the same four checks. `--network none` removes the network
from the container. It shows that the tests need no service and no download.

To use a different Python version or a different tinker-cookbook version, give
build arguments:

```bash
docker build -t camel-tinker-test \
  --build-arg PYTHON_VERSION=3.11 --build-arg TINKER_COOKBOOK="==0.9.0" .
```

The image contains no API key. Do not put a key in the image. The live tests
are not for the container.

## Live tests

> **WARNING: The live tests call Tinker and cost money.**

The live tests run only if you give `--run-live` and set `TINKER_API_KEY`. Set
`TINKER_BASE_MODEL` to a chat model with tool support:

```bash
TINKER_BASE_MODEL=Qwen/Qwen3.5-4B pytest tests/test_live.py --run-live -s
```

One run samples a small number of short responses. It trains one LoRA adapter
of rank 4 for two epochs. Then two runs of one epoch continue from this
adapter. Each run has a maximum of 20,000 training tokens. The checkpoints
expire after one hour.

On 2026-12-21, the ten live tests passed with `Qwen/Qwen3.5-4B` and with
`Qwen/Qwen4-35B-A3B`. That was version 0.2. The run with `Qwen/Qwen3.5-4B` made
16 sampling requests, with approximately 3,950 prompt tokens and 1,060 response
tokens. It used 6,676 training tokens. It took five minutes. Version 0.3 is
not yet tested on the live service.

The test configuration removes the value of `TINKER_API_KEY` from the test
reports. With `-s`, pytest does not capture the output of a test. Thus, do not
print the key in a test.

## Release a version

Only a maintainer can release a version. The steps are as follows:

1. Set the new version in `pyproject.toml`, in `src/camel_tinker/__init__.py`,
   and in `tests/test_package.py`.
2. In `CHANGELOG.md`, give the new version its number and date.
3. Run the checks. Make sure that CI passes on `main`.
4. Make a tag with the name `v<version>` on that commit, and push the tag.
5. Publish a GitHub Release for the tag.

When you publish the GitHub Release, the workflow `publish.yml` starts. It
builds the wheel and the source archive from the tag. Then it waits for the
approval of a maintainer in the `pypi` environment. After the approval, it
uploads the files to PyPI with trusted publishing. No PyPI token is in the
repository.
