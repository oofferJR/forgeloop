# Minimal Rust verifier image for forgeloop's DockerSandbox.
# rust:1-slim ships cargo + rustc; we add git for suites that invoke it.
FROM rust:1-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
CMD ["sleep", "infinity"]
