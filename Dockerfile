# syntax=docker/dockerfile:1
# The context detection API. One Dockerfile, two images (phase 6, step 5):
#
#   docker build -t context-api:onnx .                                # ONNX Runtime, no torch
#   docker build -t context-api:pytorch --build-arg ENGINE=pytorch .  # PyTorch, no onnxruntime
#   docker run --rm -p 8000:8000 context-api:onnx                     # then open /docs
#
# The models are inside the image, downloaded at build time from the commits pinned in
# settings.py, and the image runs with the Hugging Face libraries offline: a container starts
# without network access and always serves the same weights. --build-arg MODELS=teacher
# builds a smaller image with one model. Other settings are environment variables
# (CONTEXT_THREADS, CONTEXT_BATCH_SIZE; see settings.py), e.g. -e CONTEXT_THREADS=2.

# Exact versions, and the base image by digest, so a rebuild next year gets the same bytes.
ARG PYTHON_IMAGE=python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

# Stage 1: the virtual environment. uv itself stays in this stage only.
FROM ${PYTHON_IMAGE} AS build
ARG ENGINE=onnx
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Only the lock and pyproject first: this slow layer is rebuilt only when dependencies
# change, not on every code edit.
COPY pyproject.toml uv.lock ./
# --locked: fail if uv.lock is out of date instead of resolving anew.
# --only-group: just these groups, not the project's own dependencies (medspaCy, which only
# the rules baseline uses) and not the other groups (notebooks, tracking, export).
# $groups is unquoted on purpose: it must split into separate flags.
# hadolint ignore=SC2086
RUN --mount=type=cache,target=/root/.cache/uv \
    case "$ENGINE" in \
      onnx)    groups="--only-group serve --only-group serve-onnx" ;; \
      pytorch) groups="--only-group serve --only-group train" ;; \
      *) echo "ENGINE must be onnx or pytorch, got '$ENGINE'" >&2; exit 1 ;; \
    esac && \
    uv sync --locked $groups

# Stage 2: the model files, downloaded by serve/hub.py, the same function the engines use, so
# the image holds exactly the files the server reads. Only the files that decide what gets
# downloaded are copied in: the pinned commits (context/__init__.py, serve/settings.py) and
# hub.py. Docker reruns a step whenever a file copied before it changes. Copying all the code
# here made every code edit download both models again. CI then loads every model in a
# container with no network, so a missing file fails there (image_check.py measure).
FROM build AS models
ARG ENGINE=onnx
ARG MODELS=teacher,student
COPY src/clinical_insights/__init__.py /app/src/clinical_insights/
COPY src/clinical_insights/context/__init__.py /app/src/clinical_insights/context/
COPY src/clinical_insights/serve/__init__.py src/clinical_insights/serve/settings.py \
     src/clinical_insights/serve/hub.py /app/src/clinical_insights/serve/
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    HF_HOME=/data/hf \
    CONTEXT_ENGINE=${ENGINE} \
    CONTEXT_MODELS=${MODELS}
RUN python -m clinical_insights.serve.hub

# Stage 3: the image that runs. Same base, so the venv's python links resolve.
FROM ${PYTHON_IMAGE}
ARG ENGINE=onnx
ARG MODELS=teacher,student
LABEL org.opencontainers.image.title="clinical-insights context API" \
      org.opencontainers.image.source="https://github.com/aadityadas-procDNA/clinical-insights-pipeline" \
      org.opencontainers.image.licenses="MIT"
# A non-root user: a bug in the app or a library then can't change the image's files.
RUN useradd --create-home --uid 1000 app
# Biggest and most stable first, the code last: a changed layer forces every layer after it
# to be rebuilt and pushed again, so a code edit then touches only the small last layer.
COPY --from=build /app/.venv /app/.venv
COPY --from=models --chown=1000:1000 /data/hf /data/hf
COPY src/clinical_insights /app/src/clinical_insights
# PYTHONPATH instead of installing the project: installing it would pull in its dependencies.
# HF_HUB_OFFLINE: the Hugging Face libraries read only the files above, never the network.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf \
    HF_HUB_OFFLINE=1 \
    CONTEXT_ENGINE=${ENGINE} \
    CONTEXT_MODELS=${MODELS}
# Numeric, so a platform can check it's not root without reading /etc/passwd.
USER 1000
WORKDIR /app
EXPOSE 8000
# /health answers only after the models have loaded (the app loads them before serving).
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
# One worker process: the app's lock serialises inference, and a second process would hold
# a second copy of every model in memory (see docs/serving_plan.md, "Docker").
CMD ["uvicorn", "clinical_insights.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
