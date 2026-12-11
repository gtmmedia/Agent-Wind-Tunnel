FROM python:3.14.4-slim AS build

ENV UV_PROJECT_ENVIRONMENT=/opt/awt-venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1
WORKDIR /app
RUN python -m pip install --no-cache-dir uv==0.11.8
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --extra dashboard --no-editable

FROM python:3.14.4-slim
ENV PATH="/opt/awt-venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AWT_RUN_ROOT=/data
WORKDIR /app
COPY --from=build /opt/awt-venv /opt/awt-venv
COPY src ./src
COPY scenarios ./scenarios
RUN mkdir /data && chown 10001:10001 /data
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=4s --start-period=15s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8000/health',headers={'Authorization':'Bearer '+os.environ['AWT_OPERATOR_TOKEN']}),timeout=2).close()"
CMD ["uvicorn", "agent_wind_tunnel.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
