# Minimal Python verifier image for forgeloop's DockerSandbox.
# git is included so in-container verifier commands that shell out to git work; the host
# already prepares the workspace, but some test suites invoke git themselves.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
# The sandbox bind-mounts the host workspace here and runs commands via `docker exec`.
CMD ["sleep", "infinity"]
