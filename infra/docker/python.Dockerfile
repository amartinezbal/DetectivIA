# One image recipe for every Python service in the uv workspace.
#   docker build -f infra/docker/python.Dockerfile --build-arg PACKAGE=detectivia-backend .
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ARG PACKAGE
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependency layer: only manifests, so code changes don't reinstall dependencies.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/core/pyproject.toml packages/core/
COPY backend/pyproject.toml backend/
COPY workers/pyproject.toml workers/
COPY training/pyproject.toml training/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package "$PACKAGE" --no-install-workspace

COPY packages/core packages/core
COPY backend backend
COPY workers workers
COPY training training
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package "$PACKAGE"

COPY data data
