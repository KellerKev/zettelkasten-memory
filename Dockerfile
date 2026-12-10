# zettel memory server (SMCP), for deploy/compose.yaml or any container runtime.
#   docker build -t zettel-memory .
#   docker build --build-arg EXTRAS="smcp,faiss" -t zettel-memory .
FROM python:3.12-slim

ARG EXTRAS="smcp"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[${EXTRAS}]" && rm -rf /app/build

RUN useradd --system --uid 10001 --home-dir /data --shell /usr/sbin/nologin zettel \
    && mkdir -p /data && chown zettel:zettel /data && chmod 0700 /data
USER zettel
WORKDIR /data
VOLUME ["/data"]

# Listens on all interfaces inside the container; publish it only to a TLS
# proxy (deploy/compose.yaml keeps it on an internal network).
ENV ZETTEL_SMCP_HOST=0.0.0.0 \
    ZETTEL_SMCP_PORT=8765 \
    ZETTEL_SMCP_IDENTITY_KEY=/data/server.key
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8765/healthz', timeout=4).status != 200)"]

ENTRYPOINT ["python", "-m", "zettelkasten_memory.adapters.smcp_server"]
CMD ["--persist", "/data/memory.bin", "--encrypt"]
