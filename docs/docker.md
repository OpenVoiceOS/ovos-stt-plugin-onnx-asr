# Docker
<!-- agent-hint
covers: the server image, its storage, its prefetch step, Docker Compose and the image build
source: Dockerfile, docker-entrypoint.sh, docker-compose.yml, .github/workflows/docker.yml
generated: no
verify: python3 docs/check_examples.py
see: deployment.md, configuration.md
-->

The image `ghcr.io/openvoiceos/ovos-stt-plugin-onnx-asr` runs the plugin behind [ovos-stt-http-server](https://github.com/OpenVoiceOS/ovos-stt-http-server).

## Run the server

```bash
docker run -p 8080:8080 -v onnx-asr-cache:/home/ovos/.cache \
    -e XDG_DATA_HOME=/home/ovos/.cache/data \
    -e ONNX_ASR_PREFETCH_MODELS="" \
    ghcr.io/openvoiceos/ovos-stt-plugin-onnx-asr:dev
```

```bash
curl http://localhost:8080/status
```

`POST /stt` takes the raw audio bytes in the body, with the query parameters `lang`, `sample_rate` and `sample_width`.
The server also mounts an MCP endpoint at `/mcp`.

## What is in the image

| Item | Value |
| :--- | :--- |
| Software | the plugin from the checkout, `onnx-asr` with the CPU runtime, and `ovos-stt-http-server` with MCP |
| Command | `ovos-stt-server --engine ovos-stt-plugin-onnx-asr --mcp`, on port `8080` |
| User | `ovos`, uid `1000` |
| Environment | `HF_HOME` is `/home/ovos/.cache/huggingface`, and `OMP_NUM_THREADS=4` |

ONNX Runtime does not read `OMP_NUM_THREADS`, and the plugin has no key for the number of threads.
To limit the CPU use of the server, use the `--cpus` option of `docker run`.

## Keep the models

The plugin downloads each model to its model directory, `/home/ovos/.local/share/ovos_stt_plugin_onnxasr`.
A volume on `/home/ovos/.cache` does not hold that directory, so the models are lost when you create the container again.

Set `XDG_DATA_HOME` to a directory on the volume, as in the command above.
As an alternative, set [`model_dir`](configuration.md#model-files) in a mounted `mycroft.conf`.

## Configuration file

Mount your `mycroft.conf` to set the plugin:

```yaml
volumes:
  - ./mycroft.conf:/home/ovos/.config/mycroft/mycroft.conf:ro
```

## Prefetch

Before the server starts, the entry point script loads models with `onnx-asr`.
`ONNX_ASR_PREFETCH_MODELS` selects them:

| Value | What the script loads |
| :--- | :--- |
| not set | the `model` key of `mycroft.conf`, or `nemo-canary-1b-v2` |
| a list with commas | the models in the list |
| an empty string | nothing |

The script downloads into the Hugging Face cache.
The plugin loads from its model directory, not from that cache.
To skip the second copy, set the variable to an empty string.

With no `model` key, the server starts with the model of the [built-in table](languages.md) for its language.
That model can differ from the prefetched one.

A prefetch that fails does not stop the server.

## Docker Compose

`docker-compose.yml` starts the server with a named volume on `/home/ovos/.cache` and a healthcheck on `/status`.
The file names the `latest` tag.
The workflow gives that tag to a build of the `master` branch, and that branch has no image build.
Set the tag to `dev`, or use `build: .`, before you start the server.

Add `XDG_DATA_HOME=/home/ovos/.cache/data` to its `environment` list to keep the models.
The file sets `ONNX_ASR_PREFETCH_MODELS=nemo-canary-1b-v2`.
Change that value to an empty string, unless you want the script to load that model.

## Build the image

```bash
docker build -t ovos-stt-plugin-onnx-asr .
```

The [docker workflow](../.github/workflows/docker.yml) pushes the image on a push to `dev` (tag `dev`), to `master` (tag `latest`, when that branch has the workflow) and of a version tag.
On a pull request that changes the image files, it builds the image and does not push it.

---
[← Prev](models.md) · [Home](index.md) · [Next →](deployment.md)
