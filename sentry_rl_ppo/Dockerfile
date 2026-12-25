ARG RUST_IMAGE=rust:1-bookworm
ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ${RUST_IMAGE} AS sim-builder
WORKDIR /build
ENV CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse
ARG CRATES_MIRROR=""
RUN if [ -n "$CRATES_MIRROR" ]; then \
        printf '%s\n' '[source.crates-io]' 'replace-with = "mirror"' '[source.mirror]' \
          "registry = \"sparse+${CRATES_MIRROR%/}/\"" > "$CARGO_HOME/config.toml"; \
    fi
COPY config/ config/
COPY simulation/ simulation/
RUN cargo build --locked --release --manifest-path simulation/Cargo.toml --bin rmuc-sim

FROM ${PYTHON_IMAGE}
WORKDIR /app
ARG APT_MIRROR=""
RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|https\?://deb\.debian\.org/|${APT_MIRROR%/}/|g" /etc/apt/sources.list.d/debian.sources; \
    fi && apt-get update && apt-get install -y --no-install-recommends libtbbmalloc2 procps ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG PYTORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url "$PYTORCH_CPU_INDEX_URL"
COPY sentry_rl_ppo/requirements.txt sentry_rl_ppo/
ARG PIP_INDEX_URL=""
RUN torch_version=$(python -c 'from importlib.metadata import version; print(version("torch"))') \
    && set -- -r sentry_rl_ppo/requirements.txt "torch==$torch_version" \
    && if [ -n "$PIP_INDEX_URL" ]; then set -- "$@" -i "$PIP_INDEX_URL"; fi \
    && pip install --no-cache-dir "$@" \
    && python -c 'import torch; assert torch.version.cuda is None'
COPY --from=sim-builder /build/simulation/target/release/rmuc-sim /app/simulation/target/release/rmuc-sim
COPY config/ config/
COPY rmuc_arena/ rmuc_arena/
COPY examples/claude_opus55_xhigh_2027_team/ examples/claude_opus55_xhigh_2027_team/
COPY sentry_decision_ws/rl_foundation/src/ sentry_decision_ws/rl_foundation/src/
COPY sentry_decision_ws/src/sentry_arena/ sentry_decision_ws/src/sentry_arena/
COPY --chmod=0644 sentry_decision_ws/config/rl_action_points/active.json sentry_decision_ws/config/rl_action_points/
COPY sentry_rl_ppo/ sentry_rl_ppo/
# COPY --chmod also applies to new parent directories. Restore directory traversal.
RUN mkdir -p /app/sentry_rl_ppo/runs && chmod 1777 /app/sentry_rl_ppo/runs \
    && chmod 0755 sentry_decision_ws/config sentry_decision_ws/config/rl_action_points
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=${GIT_COMMIT} \
    PYTHONPATH=/app:/app/sentry_decision_ws/rl_foundation/src:/app/sentry_decision_ws/src/sentry_arena \
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    HOME=/tmp XDG_CACHE_HOME=/tmp/.cache TMPDIR=/tmp MPLCONFIGDIR=/tmp/mpl
ENTRYPOINT ["bash", "sentry_rl_ppo/run_server_pipeline.sh"]
