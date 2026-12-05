FROM python:3.11-slim

LABEL org.opencontainers.image.title="AgentRT Python Sandbox"
LABEL org.opencontainers.image.description="Minimal Python runtime for AgentRT DockerSandboxExecutor experiments"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd --gid 65532 sandbox \
    && useradd --uid 65532 --gid 65532 --create-home --shell /usr/sbin/nologin sandbox

WORKDIR /workspace
USER 65532:65532

CMD ["python", "--version"]
