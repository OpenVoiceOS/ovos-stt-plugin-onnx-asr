# ovos-stt-plugin-onnx-asr

An OVOS speech-to-text plugin (`opm.stt` entry point `ovos-stt-plugin-onnx-asr`) that runs ONNX models with `onnx-asr`.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_stt_plugin_onnxasr/__init__.py` | `OnnxASR`: config keys, model cache, downloads, `execute()` |
| `ovos_stt_plugin_onnxasr/defaults.py` | built-in model for each language, resolution order |
| `ovos_stt_plugin_onnxasr/_shims/` | adds model types and short names to `onnx-asr` |
| `ovos_stt_plugin_onnxasr/_shims/_vendored/` | model classes copied from a fork of `onnx-asr` |
| `ovos_stt_plugin_onnxasr/_wav2vec2.py` | the `wav2vec2-ctc` model type |
| `ovos_stt_plugin_onnxasr/version.py` | version, which the release workflow writes |
| `Dockerfile`, `docker-entrypoint.sh`, `docker-compose.yml` | the server image |
| `test/` | unit tests |
| `docs/` | user documentation, and `check_examples.py` |

## Test and build

`.github/workflows/unit_tests.yml` runs these, with `pip`:

```bash
uv venv .venv
uv pip install --python .venv/bin/python --prerelease=allow ".[cpu,test]"
.venv/bin/python -m pytest test/ -v
```

A second job of that workflow replaces `onnx-asr` with 0.13.0 and runs `pytest test/ -v` again.

`.github/workflows/build_tests.yml` runs `python -m build` and `pip install .`.

No workflow runs a linter.

Check the docs after a change of a config key, a model table or a Docker file:

```bash
python3 docs/check_examples.py
```

## Rules that the tests enforce

* Each `onnx_asr` requirement in `pyproject.toml` keeps the range `>=0.11.0,<0.13`, and `test/test_declared_backend.py` checks the upper limit.
* The runtime (`cpu` or `gpu`) is an extra, never a required dependency (same test file).
* Each repository of the language table declares a model type that the plugin serves, and holds its files.
* `FP32_ONLY_MODELS` equals the set of those repositories with no int8 files.
* `test/test_registry_models_resolvable.py` checks these two rules. It needs the network.

One rule for new tests:

* `test/conftest.py` puts a stub `onnx_asr` in `sys.modules`. The test order is random, so a test that replaces the stub must put it back.

## Rules for the code

* The headers of the files in `_shims/_vendored/` say: copy them again from the fork, do not edit the code.
* Registration in `_shims` never replaces a model type of the installed `onnx-asr`.
