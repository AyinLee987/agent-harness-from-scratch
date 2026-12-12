# syntax=docker/dockerfile:1
# Both stages must use the same base: the venv's python symlink points at /usr/local/bin.
ARG PYTHON_VERSION=3.12

# ---------- Stage 1: install dependencies into a venv ----------
FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
# Only the manifests: this layer stays cached until a requirements file changes.
COPY requirements-runtime.txt requirements-vectors.txt \
     requirements-parsing.txt requirements-tokenizers.txt ./
# The cache mount speeds up rebuilds and keeps pip's cache out of the image.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-runtime.txt -r requirements-vectors.txt \
                -r requirements-parsing.txt -r requirements-tokenizers.txt

# ---------- Stage 2: runtime ----------
FROM python:${PYTHON_VERSION}-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    AGENT_LOG_DIR=/app/data/logs

# Fixed numeric UID/GID: Kubernetes runAsNonRoot can only verify a numeric user.
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home \
            --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# One COPY per dir (a multi-source COPY would flatten the dirs). Rarely changed first.
# Owned by root and mode 755: the app user cannot modify code (also fixes /mnt/c's 777).
COPY --chmod=755 config ./config
COPY --chmod=755 skills   ./skills
COPY --chmod=755 examples ./examples
COPY --chmod=755 web    ./web
COPY --chmod=755 agent  ./agent
COPY --chmod=755 app    ./app

# The only writable path: SQLite DBs and per-run logs. Mount a volume here.
RUN mkdir -p /app/data/logs && chown -R app:app /app/data

USER 10001:10001
EXPOSE 8000

# slim has no curl, so the check uses Python. (Kubernetes ignores this and uses probes.)
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)" || exit 1

# Exec form: uvicorn is PID 1 and receives SIGTERM directly, so lifespan cleanup runs.
CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
