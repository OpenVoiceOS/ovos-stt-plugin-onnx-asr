# Configuration
<!-- agent-hint
covers: model selection, language hints, load failures, memory, CPU only, GPU, padding and model files
source: ovos_stt_plugin_onnxasr/__init__.py, ovos_stt_plugin_onnxasr/defaults.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: ../README.md, languages.md, models.md
-->

This page says which model serves a request, and how to control the memory, the hardware and the model files.
The [README](../README.md#configuration) lists all the keys.

## Which model serves a request

The first rule that gives a model wins:

1. An entry of `lang2model` for the language.
2. An environment variable `ONNX_ASR_DEFAULT_<LANG>` for the language.
3. The `model` key.
4. The entry of the built-in table for the language, see [languages](languages.md).
5. The fallback model, `nemo-canary-1b-v2`.

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "lang2model": {
        "ru": "gigaam-v2-rnnt"
      }
    }
  }
}
```

The keys of `lang2model` are language tags.
The name of an environment variable has `_` in place of `-`, for example `ONNX_ASR_DEFAULT_PT_BR`.
In a language tag, upper case and lower case do not matter, and `_` matches `-`.
A full tag wins over its language part.
When no key is equal to the tag of the request, the plugin takes the nearest tag that the OpenVoiceOS language rules accept.

`model` serves each language that rules 1 and 2 do not name.
Leave `model` out to get the model of the built-in table.

The plugin loads the model for its own language when it starts.
It loads each other model at the first request that needs it.

## Language hint

Some model families accept the language of the request.
The plugin sends the first part of the tag, for example `pt` for `pt-BR`.

| Model family | What the plugin sends |
| :--- | :--- |
| Whisper | `language`, only when the model vocabulary has the language |
| Canary (NeMo Conformer with the AED decoder) | `language` and `target_language`. A language that the model vocabulary does not have gives an error, see [issue 75](https://github.com/OpenVoiceOS/ovos-stt-plugin-onnx-asr/issues/75) |
| `speech-llm` | `language` |
| `wav2vec2-adapters` | `language`, which selects the adapter. A language that has no adapter gives an error, see [issue 75](https://github.com/OpenVoiceOS/ovos-stt-plugin-onnx-asr/issues/75). After a restart, a language whose adapter is not in the model directory also gives an error, see [issue 74](https://github.com/OpenVoiceOS/ovos-stt-plugin-onnx-asr/issues/74) |
| All other families | nothing |

A Whisper model that does not have the language detects the language itself.
For a family that gets no hint, select a model for the language with `lang2model`.

## When a model does not load

A request whose model does not load gets the fallback model.
The fallback model is the `model` key, when you set it.
The log then has a warning that names the two models.
The plugin tries the failed model again after 60 seconds.

At start-up the same substitution applies.
When the fallback model does not load, the plugin raises the error.

## Memory

Each loaded model stays in memory.
A server with many languages then holds many models.
`max_loaded_models` sets a limit:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "max_loaded_models": 2
    }
  }
}
```

At the limit, the plugin removes the model that was unused for the longest time, then loads the next one.
A value that is not a number, or is less than 1, gives an error in the log and no limit.

The limit controls the cache, not the peak memory.
A model that transcribes a request stays in memory until that request ends.

## CPU only

`cpu_models_only` keeps large models out of a deployment that has no GPU:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "cpu_models_only": true
    }
  }
}
```

The check reads only the model id.
A model is large when its id names 0.6b parameters or more, for example `nemo-parakeet-tdt-0.6b-v3`.
A model with no size in its id stays.

With this key:

* The built-in table loses its large models, see [languages](languages.md).
* The fallback model is `whisper-base`.
* The plugin raises an error at start-up when `model` or `lang2model` names a large model.

The check does not read the `ONNX_ASR_DEFAULT_<LANG>` variables.

## GPU

A GPU needs the `gpu` extra and a CUDA and cuDNN runtime that match it.
Remove `onnxruntime` before you install the extra:

```bash
uv pip uninstall onnxruntime
uv pip install --prerelease=allow "ovos-stt-plugin-onnx-asr[gpu]"
```

`onnxruntime` and `onnxruntime-gpu` write the same Python module.
The installer reports no conflict between them.
With the two installed, CUDA can be off with no error.

Then set `use_cuda`:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "use_cuda": true
    }
  }
}
```

To select other execution providers, for example TensorRT, set the list in `providers`.

`provider_options` passes options to a provider that `providers` or `use_cuda` selects:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "use_cuda": true,
      "provider_options": {"CUDAExecutionProvider": {"cudnn_conv_algo_search": "HEURISTIC"}}
    }
  }
}
```

A bool is passed as `"1"` or `"0"`. An entry of `providers` can also be a `[name, options]` pair.
Options that are not a map, and entries with no provider name, are logged as errors and ignored.
On a GeForce RTX 4060 Laptop GPU, `HEURISTIC` gave no steady gain, so measure an option on your own GPU before you keep it.

### Steady response times

On the CUDA execution provider, a request is slower when its audio length differs from the length before.
`pad_to_seconds` appends silence up to the next multiple of the value, so most requests have one length:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "use_cuda": true,
      "pad_to_seconds": 4
    }
  }
}
```

A comment in `ovos_stt_plugin_onnxasr/__init__.py` records one measurement.
On a Tesla P40 with `nemo-parakeet-tdt-0.6b-v3`, a request took 559 ms without padding and 186 ms with padding to 4 seconds.

The silence can change the text, for example "ten" can become "10".
Audio that is longer than the value goes to the next multiple.
On a CPU, longer audio is more work, so measure the effect before you set the key.

`mask_pad_to_seconds` pads to the same length, and gives the model the true length, as for a batch of clips of unequal length.
The encoder then masks the padding, and does not hear silence:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "use_cuda": true,
      "mask_pad_to_seconds": 4
    }
  }
}
```

On a GeForce RTX 4060 Laptop GPU with `nemo-parakeet-tdt-0.6b-v3`, a request of a new length took 27 ms, against 124 to 168 ms without padding.
The text was the same in 36 of 36 requests. With `pad_to_seconds` set to 4, the text of 4 of them changed.

Compare the text on your own clips first: a model whose encoder ignores the length hears the padding.
With an onnx-asr that has no such input, the plugin logs a warning and does not pad.
When both keys are set, `pad_to_seconds` pads first.

For both keys, a value that is not a positive number gives an error in the log, and no padding.

## Model files

Each model has its own directory: `<model_dir>/<model id>`, with `--` in place of `/`.
The plugin downloads a model when its directory does not exist.
When the directory exists, the plugin loads the files that are in it.
To use files that you have, put them in that directory.
The `model` key takes a short name or a repository id, not a path.

The next load can finish a download that stopped part way.
The plugin then fetches only the files that are absent, from the same commit of the repository.
It needs the download records of the Hugging Face client, which the client removes on Windows.
A file lock `<directory>.lock` lets one process at a time download.

When the directory has the fp32 files and not the files of `quantization`, the plugin loads fp32 and logs a warning.
Remove the directory to download the other files.

Some models of the built-in table have fp32 weights only.
The plugin loads those in fp32 when `quantization` is set, see [languages](languages.md).

For any other model, the repository can have no files for the `quantization` that you set.
The first load then fails, and leaves a directory with no weights.
The plugin does not complete that directory, also after you correct the key, see [issue 73](https://github.com/OpenVoiceOS/ovos-stt-plugin-onnx-asr/issues/73).
Remove the directory, then start the plugin again.

---
[Home](index.md) · [Next →](languages.md)
