# Models
<!-- agent-hint
covers: the model types that load, how to name a model, and the short names
source: ovos_stt_plugin_onnxasr/_shims/__init__.py, ovos_stt_plugin_onnxasr/_shims/_model_repos.py, ovos_stt_plugin_onnxasr/_wav2vec2.py
generated: no
verify: python3 docs/check_examples.py
see: configuration.md, languages.md
-->

This page says which models load, and how to name one.

A model loads when its `config.json` declares a `model_type` that `onnx-asr` or the plugin knows.

## Name a model

Set `model` to a Hugging Face repository id, or to a short name:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {
      "model": "OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-zulu-onnx"
    }
  }
}
```

`onnx-asr` has its own short names, for example `nemo-parakeet-tdt-0.6b-v3`, `gigaam-v2-rnnt` and `whisper-base`.
For its full list, see [onnx-asr](https://github.com/istupakov/onnx-asr).

The plugin transcribes a complete recording. It does not stream.

## Model types of onnx-asr

`onnx-asr` has its own model types for NeMo Conformer, FastConformer and Canary, for Whisper, for Vosk and Kaldi transducers, for GigaAM and for T-one.

## Model types that the plugin adds

The plugin adds these types to `onnx-asr` when it starts. They need no setting and no extra package.

| Architecture | Model type |
| :--- | :--- |
| wav2vec2 and XLS-R CTC | `wav2vec2-ctc` |
| wav2vec2 with one adapter for each language (MMS) | `wav2vec2-adapters` |
| ESPnet E-Branchformer, CTC and attention decoder | `espnet-ctc`, `espnet-aed` |
| Granite Speech NAR | `granite-nar` |
| Moonshine | `moonshine`, `moonshine-tiny`, `moonshine-base` |
| Omnilingual ASR CTC | `omnilingual-ctc` |
| Paraformer | `paraformer` |
| SenseVoice | `sensevoice` |
| Audio encoder with a causal language model | `speech-llm` |

A model type that loads does not prove that a given conversion transcribes well. Test the model that you want to use.

## Short names

The plugin adds a short name for some [OpenVoiceOS](https://huggingface.co/OpenVoiceOS) conversions:

| Short name | Repository |
| :--- | :--- |
| `espnet-ctc` | `OpenVoiceOS/inesc-id-ebranch-w2vbert2-ep-ctc-onnx` |
| `espnet-aed` | `OpenVoiceOS/inesc-id-ebranch-w2vbert2-ep-aed-onnx` |
| `granite-nar` | `OpenVoiceOS/granite-speech-4.1-2b-nar-onnx` |
| `moonshine-tiny` | `OpenVoiceOS/moonshine-tiny-onnx` |
| `moonshine-base` | `OpenVoiceOS/moonshine-base-onnx` |
| `omnilingual-ctc` | `OpenVoiceOS/omnilingual-asr-ctc-1b-onnx` |
| `paraformer` | `OpenVoiceOS/paraformer-zh-onnx` |
| `sensevoice` | `OpenVoiceOS/sensevoice-small-onnx` |
| `speech-llm` | `OpenVoiceOS/qwen3-asr-0.6b-onnx` |
| `wav2vec2-adapters` | `OpenVoiceOS/mms-1b-all-onnx` |

A short name that `onnx-asr` has keeps the repository that `onnx-asr` gives it.
A type with one conversion for each language, such as `wav2vec2-ctc`, has no short name. Give its repository id.

## When onnx-asr has a type

The plugin never replaces a model type of the installed `onnx-asr`.
Each architecture is added on its own. When one fails, the plugin logs a warning and adds the others.

The plugin supports `onnx-asr` `>=0.11.0,<0.13`.
The types that it adds use parts of `onnx-asr` that later versions do not have.

---
[← Prev](languages.md) · [Home](index.md) · [Next →](docker.md)
