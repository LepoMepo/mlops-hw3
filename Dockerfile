FROM ghcr.io/astral-sh/uv:0.10.12 AS uv
FROM python:3.12.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project
COPY app app
COPY prompts prompts
COPY conf conf
COPY nimbusdesk nimbusdesk
COPY tools tools
COPY tests tests
COPY data data
COPY identity.py ticket_types.py ./
ENV PATH="/app/.venv/bin:${PATH}"
