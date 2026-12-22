# Ebbi: the Rust core and its browser (BrowserOS neo) in one image.
# Built inside Docker so the server needs no Rust toolchain.
ARG NEO_VERSION=latest

FROM rust:1-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked -p ebbi-core && cp target/release/ebbi-core /ebbi-core

# BrowserOS neo (AGPL-3.0-or-later, pulled from its registry): Chromium-based browser for agents
# with a built-in MCP server (loopback :9010) and a noVNC viewer (:6080).
FROM ghcr.io/browseros-ai/neo:${NEO_VERSION}
# Documents: PDF text and pages (poppler), archives (bsdtar), pictures (ImageMagick with HEIC).
RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils poppler-data libarchive-tools imagemagick libheif-plugin-libde265 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --uid 10001 --create-home ebbi && mkdir -p /data /browser && chown ebbi:ebbi /data
COPY --from=build /ebbi-core /usr/local/lib/ebbi/ebbi-core
# `ebbi-core` on PATH runs the binary as user ebbi, also under `docker exec`.
COPY --chmod=755 docker/ebbi-core.sh /usr/local/bin/ebbi-core
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/ebbi-entrypoint
ENV EBBI_DATA_DIR=/data \
    EBBI_BROWSER_BUNDLED=1 \
    NEO_DATA_DIR=/browser \
    NEO_SCREEN=1280x800
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${EBBI_HTTP_PORT:-8787}/health" >/dev/null || exit 1
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/ebbi-entrypoint"]
