FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-project --no-default-groups --extra transformer

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable --extra transformer

# The model is baked in, so never call the Hugging Face Hub.
ENV HF_HUB_OFFLINE=1 \
    SEARCH_QUERY=/app/.configs/search-query.txt \
    MODEL_PREFILTER=/app/.configs/models/prefilter \
    PROMPT_HIGH_RECALL=/app/.configs/prompts/high_recall.txt \
    PROMPT_BALANCED=/app/.configs/prompts/balanced.txt \
    PROMPT_HIGH_PRECISION=/app/.configs/prompts/high_precision.txt

CMD ["robot"]
