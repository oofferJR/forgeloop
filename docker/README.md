# forgeloop verifier images

These are the images `DockerSandbox` runs verifier commands inside. The sandbox prepares the git
workspace on the **host** and bind-mounts it at `/workspace`; the container only needs the
toolchain to run `setup` + `checks`.

## Build

```bash
cd forgeloop
docker build -f docker/python.Dockerfile -t forgeloop-python:3.12 .
docker build -f docker/rust.Dockerfile   -t forgeloop-rust:1     .
```

## Use

Pin an image per task in the task YAML:

```yaml
sandbox: docker
verifier:
  image: forgeloop-python:3.12   # optional; defaults to python:3.12-slim / rust:1-slim
  network: false                 # default — container runs with --network none
  checks:
    - python test_parser.py
```

If `verifier.image` is omitted, `DockerSandbox` picks a sane default per `language`
(`python` -> `python:3.12-slim`, `rust` -> `rust:1-slim`, else `debian:stable-slim`), so you can
use the stock public images without building anything.

## Isolation

By default the container is started with `--network none` (no network) and only the workspace
directory is mounted. Set `verifier.network: true` on a task to allow network access (e.g. for a
`pip install` / `cargo fetch` setup step). Each run starts a fresh container and removes it
(`docker rm -f`) on cleanup.
