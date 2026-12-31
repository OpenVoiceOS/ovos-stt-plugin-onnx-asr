# ovos-stt-plugin-onnx-asr
<!-- agent-hint
covers: what the plugin does, how to install it, its configuration keys and one Python example
source: ovos_stt_plugin_onnxasr/__init__.py, ovos_stt_plugin_onnxasr/defaults.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

An [OpenVoiceOS](https://github.com/OpenVoiceOS) speech-to-text plugin that transcribes on your own machine.
It runs ONNX models with [onnx-asr](https://github.com/istupakov/onnx-asr) and ONNX Runtime, and it does not need PyTorch.
It picks a model for each language, or serves the model that you name.

## Install

```bash
uv pip install --prerelease=allow "ovos-stt-plugin-onnx-asr[cpu]"
```

Use `--prerelease=allow` because only the prereleases on PyPI have the features that these pages describe.

Select exactly one runtime extra.
`[cpu]` installs `onnxruntime`.
`[gpu]` installs `onnxruntime-gpu`, see [GPU](docs/configuration.md#gpu).
Without a runtime the plugin does not load, and the error names the two extras.

Install the plugin in the environment that runs OpenVoiceOS, and restart OpenVoiceOS.

## Configuration

Set the plugin in `mycroft.conf`:

```json
{
  "stt": {
    "module": "ovos-stt-plugin-onnx-asr",
    "ovos-stt-plugin-onnx-asr": {}
  }
}
```

All the keys go in the `ovos-stt-plugin-onnx-asr` section, and all are optional.

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | none | One model for every language: a short name or a Hugging Face repository id. |
| `lang2model` | `{}` | A model for each language tag that it names. |
| `quantization` | none | The quantization of the files to load, for example `int8`. |
| `model_dir` | `~/.local/share/ovos_stt_plugin_onnxasr` | The root of the model directories. `XDG_DATA_HOME` changes the default. |
| `max_loaded_models` | none | The largest number of models that stay in memory. Unset, there is no limit. |
| `pad_to_seconds` | none | Appends silence to the audio, up to the next multiple of this length. |
| `mask_pad_to_seconds` | none | Pads the audio the same way, and gives the model the true length, so it does not hear the padding. |
| `cpu_models_only` | `false` | Removes the large models from the built-in table. |
| `providers` | none | A list of ONNX Runtime execution providers. It overrides `use_cuda`. |
| `provider_options` | none | Options of each execution provider, as a map from provider name to its onnxruntime options. |
| `use_cuda` | `false` | Selects the CUDA execution provider, with the CPU as the second choice. |
| `lang` | the OpenVoiceOS language | The language of a request that names none. |

With no `model` key, a built-in table selects the model for each language.
The first load of a model downloads it from Hugging Face.
See [configuration](docs/configuration.md) for the order of these choices.

## Example

```python
from ovos_plugin_manager.utils.audio import AudioData
from ovos_stt_plugin_onnxasr import OnnxASR

stt = OnnxASR(config={"lang": "en-US"})
audio = AudioData.from_file("speech.wav")
print(stt.execute(audio, language="en-US"))
```

`speech.wav` is a recording of yours.
The constructor loads the model for `lang`, so the first run downloads it.
`execute()` returns the text.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Configuration](docs/configuration.md) | Model selection, language hints, memory, CPU only, GPU and model files |
| [Languages](docs/languages.md) | The built-in model for each language tag |
| [Models](docs/models.md) | The model types that load, and the short names |
| [Docker](docs/docker.md) | The server image, its storage and its prefetch step |
| [Deployment](docs/deployment.md) | The plugin in a long-running server |
| [OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/stt-plugins-reference/) | This plugin among the other OpenVoiceOS STT plugins |

## Credits

* [istupakov/onnx-asr](https://github.com/istupakov/onnx-asr) is the library that runs the models.
* The model classes that the plugin adds come from [TigreGotico/onnx-asr](https://github.com/TigreGotico/onnx-asr), a fork of it under the MIT license.

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

[Apache-2.0](LICENSE)
