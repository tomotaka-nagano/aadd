# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.7.7 AS uv
FROM python:3.13-slim-bookworm AS build

RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
RUN --mount=type=secret,id=github_token,required=true \
    GIT_TERMINAL_PROMPT=0 \
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0=credential.https://github.com.helper \
    GIT_CONFIG_VALUE_0='!f() { if [ "$1" = get ]; then printf "username=x-access-token\npassword=%s\n" "$(cat /run/secrets/github_token)"; fi; }; f' \
    uv sync --locked --no-dev --no-editable

FROM python:3.13-slim-bookworm

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    curl -fsSL https://aka.ms/InstallAzureCLIDeb -o /tmp/install-azure-cli.sh && \
    bash /tmp/install-azure-cli.sh && \
    rm /tmp/install-azure-cli.sh && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=build /app/.venv /app/.venv
ARG AADD_UID=1000
ARG AADD_GID=1000
RUN test "$AADD_UID" -gt 0 && test "$AADD_GID" -gt 0 && \
    groupadd --non-unique --gid "$AADD_GID" aadd && \
    useradd --uid "$AADD_UID" --gid aadd --create-home --no-log-init aadd && \
    install -d -o aadd -g aadd /app/data
ENV PATH="/app/.venv/bin:$PATH" \
    AZURE_CONFIG_DIR=/home/aadd/.azure \
    PYTHONUNBUFFERED=1

USER aadd
EXPOSE 8001
CMD ["python", "-m", "uvicorn", "aadd.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
