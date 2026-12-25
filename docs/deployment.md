# Deployment
<!-- agent-hint
covers: the plugin in a long-running server: the configuration, its check, memory and healthcheck
source: ovos_stt_plugin_onnxasr/__init__.py, docker-compose.yml
generated: no
verify: python3 docs/check_examples.py
see: docker.md, configuration.md
-->

This page says how to run the plugin in a long-running speech-to-text server.

## Start a server without Docker

Install the plugin and `ovos-stt-http-server` in one environment, then start the server:

```bash
uv pip install --prerelease=allow "ovos-stt-plugin-onnx-asr[cpu]" "ovos-stt-http-server>=0.26.0a1"
ovos-stt-server --engine ovos-stt-plugin-onnx-asr --port 8080
```

The server floor is a prerelease, because a comment in the `Dockerfile` says that the last stable server does not accept this plugin.

## Configuration

The server reads the section `stt.ovos-stt-plugin-onnx-asr` of `mycroft.conf`:

```json
{
  "stt": {
    "ovos-stt-plugin-onnx-asr": {
      "lang2model": {
        "ru": "gigaam-v2-rnnt"
      },
      "max_loaded_models": 2
    }
  }
}
```

The server ignores a section with another name, with no error.

## Check that the configuration applies

At start-up, the log has a line `loading onnx-asr model: <id>`.
That is the model for the language of the server.
When it is not the model that you expect, check the path of the file, the section name and the JSON syntax.

## Memory

Set [`max_loaded_models`](configuration.md#memory) when the server gets requests in many languages.
A request keeps its model until it ends, so the peak memory can be higher than the limit.

`docker-compose.yml` also sets `mem_limit: 6g` for the container.
Increase it when you keep more or larger models.

## First request of a language

The first request for a model that is not on disk waits for the download.
A request for another model that must load waits for it too, because the plugin loads one model at a time.

## Healthcheck

Use `/status`, not a transcription request. `/status` does not load a model.
A transcription request can wait for a download, and then a healthcheck reports a failed server.

```yaml
healthcheck:
  test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/status')"]
  interval: 60s
  timeout: 10s
  retries: 3
  start_period: 60s
```

The server answers after the prefetch step and the load of the first model.
Set `start_period` to a value that covers your downloads.

---
[← Prev](docker.md) · [Home](index.md)
