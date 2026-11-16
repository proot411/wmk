# syntax=docker/dockerfile:1.6
FROM python:3.12-slim AS base

# FFmpeg for video encode/decode; tini for correct signal handling.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so the layer is cached across code changes.
COPY pyproject.toml README.md ./
COPY core ./core
RUN pip install --no-cache-dir ".[api]"

# Run as an unprivileged user: the API only needs /tmp and its own workdir.
RUN useradd --create-home --uid 10001 wmark \
    && mkdir -p /app/data /tmp/wmark \
    && chown -R wmark:wmark /app/data /tmp/wmark
USER wmark

ENV TMPDIR=/tmp/wmark \
    PYTHONUNBUFFERED=1 \
    WMARK_HOST=0.0.0.0 \
    WMARK_PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status==200 else 1)"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["sh", "-c", "uvicorn watermark_core.api:app --host ${WMARK_HOST} --port ${WMARK_PORT} --workers 1"]
