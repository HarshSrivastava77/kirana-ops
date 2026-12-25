FROM ghcr.io/astral-sh/uv:0.12.17 AS uv

FROM python:3.11-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=.venv-local \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md .python-version ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev

FROM python:3.11-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 kirana \
    && useradd --uid 10001 --gid kirana --create-home kirana
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=.venv-local \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv-local/bin:$PATH"
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=builder /app/.venv-local /app/.venv-local
COPY pyproject.toml uv.lock README.md .python-version ./
COPY src/ ./src/
COPY data/ ./data/
RUN python -c "import kirana.api.main; from kirana.domain.rates import load_rates; assert load_rates()"
RUN mkdir -p /app/data/uploads && chown kirana:kirana /app/data/uploads
USER kirana
EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8010')+'/health',timeout=2).close()"
CMD ["sh", "-c", "exec uvicorn kirana.api.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8010} --proxy-headers --no-access-log"]
