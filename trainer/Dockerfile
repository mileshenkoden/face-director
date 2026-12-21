FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" \
    PATH="/app/.venv/bin:$PATH"

RUN uv python install 3.12 && chmod -R a+rX /opt/uv

WORKDIR /app

# Two-stage dependency layer caching (no unused conda/pytorch base layers)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra cuda --extra ingest --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY README.md ./
RUN uv sync --locked --no-dev --extra cuda --extra ingest

RUN useradd -m -u 10001 trainer && chown -R trainer:trainer /app
USER trainer

CMD ["face-director-train", "--synthetic-test", "--output-dir", "/tmp/smoke"]
