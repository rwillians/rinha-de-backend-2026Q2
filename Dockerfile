# syntax=docker/dockerfile:1.6

FROM rust:1.90-bookworm AS builder
WORKDIR /build
ARG TARGETARCH

COPY rust-toolchain.toml .tool-versions Cargo.toml ./
COPY crates/index/Cargo.toml crates/index/Cargo.toml
COPY crates/build_index/Cargo.toml crates/build_index/Cargo.toml
COPY crates/server/Cargo.toml crates/server/Cargo.toml
RUN mkdir -p crates/index/src crates/build_index/src crates/server/src crates/server/src/bin \
 && echo 'fn main(){}' > crates/build_index/src/main.rs \
 && echo 'fn main(){}' > crates/server/src/main.rs \
 && echo 'fn main(){}' > crates/server/src/bin/calibrate.rs \
 && echo '' > crates/index/src/lib.rs \
 && echo 'pub fn _stub(){}' > crates/server/src/lib.rs

# Architecture-specific codegen.
#  - amd64 (eval host: Mac Mini Haswell, Ubuntu 24.04): enable AVX2.
#  - arm64 (dev on Apple Silicon): native NEON is already in the base ISA.
RUN if [ "$TARGETARCH" = "amd64" ]; then \
        echo "[builder] amd64 + haswell/avx2" \
        && export RUSTFLAGS="-C target-cpu=haswell -C target-feature=+avx2,+bmi2,+sse4.2,+fma,+popcnt"; \
    else \
        echo "[builder] $TARGETARCH native" \
        && export RUSTFLAGS="-C target-cpu=native"; \
    fi \
 && cargo build --release --bin server || true

COPY crates ./crates
RUN touch crates/index/src/lib.rs crates/server/src/main.rs crates/server/src/lib.rs \
 && if [ "$TARGETARCH" = "amd64" ]; then \
        export RUSTFLAGS="-C target-cpu=haswell -C target-feature=+avx2,+bmi2,+sse4.2,+fma,+popcnt"; \
    else \
        export RUSTFLAGS="-C target-cpu=native"; \
    fi \
 && cargo build --release --bin server

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /build/target/release/server /usr/local/bin/server
COPY data/index.bin /srv/index.bin
ENV RINHA_INDEX=/srv/index.bin
ENV RINHA_BIND=0.0.0.0:8080
ENTRYPOINT ["/usr/local/bin/server"]
