# A clean Linux environment for the offline checks of camel-tinker: lint, type
# check, and tests. The image has no Tinker key, and the tests call no service.
#
#   docker build -t camel-tinker-test .
#   docker run --rm --network none camel-tinker-test
#
# To test another Python version or another tinker-cookbook version:
#
#   docker build -t camel-tinker-test \
#     --build-arg PYTHON_VERSION=3.11 --build-arg TINKER_COOKBOOK="==0.9.0" .

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# psutil is a dependency of camel-ai. For Linux on ARM (for example, Docker on a
# Mac with Apple silicon), the installation builds psutil from source. This
# needs a C compiler.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

# CPU-only torch keeps the image small. tinker-cookbook needs torch. The cache
# mount keeps the downloads for the next build. It is not a part of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --index-url https://download.pytorch.org/whl/cpu torch

# The dependencies change less often than the code. Thus, they have their own
# layer, which needs only pyproject.toml. The empty files stand for the files
# that the package metadata names. `COPY . .` replaces them below.
COPY pyproject.toml ./
# An empty value installs the newest tinker-cookbook that pyproject.toml permits.
ARG TINKER_COOKBOOK=""
RUN --mount=type=cache,target=/root/.cache/uv \
    mkdir -p src/camel_tinker \
    && touch README.md LICENSE src/camel_tinker/__init__.py \
    && uv pip install --system -e ".[dev]" ${TINKER_COOKBOOK:+"tinker-cookbook${TINKER_COOKBOOK}"} \
    && uv pip list --system | grep -iE "^(camel-ai|tinker|tinker-cookbook|tml-renderers|openai|pydantic|torch|mcp) "

COPY . .

CMD ["sh", "-c", "ruff check . && ruff format --check . && mypy && pytest"]
