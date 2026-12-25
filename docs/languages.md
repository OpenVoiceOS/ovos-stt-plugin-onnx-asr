# Languages
<!-- agent-hint
covers: the model that the built-in table gives for each language tag
source: ovos_stt_plugin_onnxasr/defaults.py
generated: the table under "Registry" comes from `python3 docs/check_examples.py --print-languages`
verify: python3 docs/check_examples.py
see: configuration.md, models.md
-->

This page lists the model that serves each language when you name no model.
The `model` key, `lang2model` and the `ONNX_ASR_DEFAULT_<LANG>` variables come before this table, see [configuration](configuration.md#which-model-serves-a-request).

A tag with no entry gets the nearest entry that the OpenVoiceOS language rules accept.
When there is none, it gets the fallback model: `nemo-canary-1b-v2`, or `whisper-base` with `cpu_models_only`.

`nemo-canary-1b-v2` has a fixed list of languages.
A request in a language that is not in its vocabulary, for example `mwr`, fails with a `KeyError`, see [issue 75](https://github.com/OpenVoiceOS/ovos-stt-plugin-onnx-asr/issues/75).
Name a model for such a language in `lang2model`.

## How to read the table

* **Entry**: the key of the built-in table that serves the tag.
* **Weights**: `fp32 only` means that the plugin loads fp32 for this model, also when `quantization` is set.
* **With `cpu_models_only`**: `removed` means that the key `cpu_models_only` takes the entry out of the table.

Some tags need care:

* `ga` is Irish and has no entry. `gaa` is Ga, the language of Accra.
* The `misterkissi` wav2vec2 models are accurate on audio like their training data, and much less accurate on other audio. Test them on your own audio.

## Other Portuguese models

For European Portuguese, a comment in `defaults.py` names these conversions as alternatives.
Set one of them with `lang2model`.

* `OpenVoiceOS/inesc-id-ebranch-w2vbert2-ep-ctc-onnx`
* `OpenVoiceOS/inesc-id-ebranch-w2vbert2-ep-aed-onnx`
* `OpenVoiceOS/inesc-id-whisperlv3-ft-ep-onnx`
* `OpenVoiceOS/camoes-whisper-asr-onnx`

More conversions are in the [OpenVoiceOS STT collection](https://huggingface.co/collections/OpenVoiceOS/stt-asr-onnx) on Hugging Face.

## Registry

| Tag | Entry | Model | Weights | With `cpu_models_only` |
| :--- | :--- | :--- | :--- | :--- |
| `pt-PT` | `pt` | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pt-onnx` | - | removed |
| `pt-BR` | `pt` | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pt-onnx` | - | removed |
| `es-CO` | `es` | `OpenVoiceOS/stt_es_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `fr-FR` | `fr` | `OpenVoiceOS/stt_fr_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `it-IT` | `it` | `OpenVoiceOS/stt_it_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `de-DE` | `de` | `OpenVoiceOS/stt_de_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `nl-NL` | `nl` | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-nl-onnx` | - | removed |
| `da-DK` | `da` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `kab` | `kab` | `OpenVoiceOS/nvidia-kab-conformer-transducer-large-onnx` | - | kept |
| `hi-IN` | `hi` | `OpenVoiceOS/ai4bharat-indicconformer-hi-onnx` | - | kept |
| `bn-IN` | `bn` | `OpenVoiceOS/ai4bharat-indicconformer-bn-onnx` | - | kept |
| `mwr` | no entry | - | - | - |
| `af` | `af` | `whisper-base` | - | kept |
| `ar` | `ar` | `OpenVoiceOS/stt_ar_fastconformer_hybrid_large_pcd_v1.0_onnx` | - | kept |
| `as` | `as` | `whisper-base` | - | kept |
| `be` | `be` | `OpenVoiceOS/stt_be_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `bg` | `bg` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `brx` | `brx` | `OpenVoiceOS/ai4bharat-indicconformer-brx-onnx` | - | kept |
| `bs` | `bs` | `whisper-base` | - | kept |
| `ca` | `ca` | `OpenVoiceOS/nvidia-ca-conformer-transducer-large-onnx` | - | kept |
| `cs` | `cs` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `cy` | `cy` | `whisper-base` | - | kept |
| `doi` | `doi` | `OpenVoiceOS/ai4bharat-indicconformer-doi-onnx` | - | kept |
| `el` | `el` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `en` | `en` | `nemo-parakeet-tdt-0.6b-v2` | - | removed |
| `eo` | `eo` | `OpenVoiceOS/nvidia-eo-conformer-transducer-large-onnx` | - | kept |
| `et` | `et` | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-et-onnx` | - | removed |
| `eu` | `eu` | `OpenVoiceOS/hitz-eu-conformer-transducer-large-v2-onnx` | - | kept |
| `fa` | `fa` | `OpenVoiceOS/nvidia-fa-fastconformer-hybrid-large-onnx` | - | kept |
| `fat` | `fat` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-fante-onnx` | fp32 only | kept |
| `fi` | `fi` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `fon` | `fon` | `OpenVoiceOS/misterkissi-whisper-small-fongbe-onnx` | fp32 only | kept |
| `gaa` | `gaa` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-ga-onnx` | fp32 only | kept |
| `gl` | `gl` | `OpenVoiceOS/proxectonos-gl-conformer-ctc-large-onnx` | fp32 only | kept |
| `gu` | `gu` | `OpenVoiceOS/ai4bharat-indicconformer-gu-onnx` | - | kept |
| `he` | `he` | `whisper-base` | - | kept |
| `hr` | `hr` | `OpenVoiceOS/stt_hr_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `ht` | `ht` | `OpenVoiceOS/misterkissi-whisper-small-haitian-creole-onnx` | fp32 only | kept |
| `hu` | `hu` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `hy` | `hy` | `OpenVoiceOS/stt_hy_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `id` | `id` | `whisper-base` | - | kept |
| `is` | `is` | `whisper-base` | - | kept |
| `ja` | `ja` | `OpenVoiceOS/nvidia-parakeet-tdt_ctc-0.6b-ja-onnx` | - | removed |
| `ka` | `ka` | `OpenVoiceOS/stt_ka_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `kk` | `kk` | `OpenVoiceOS/stt_kk_ru_fastconformer_hybrid_large_onnx` | - | kept |
| `kn` | `kn` | `OpenVoiceOS/ai4bharat-indicconformer-kn-onnx` | - | kept |
| `ko` | `ko` | `OpenVoiceOS/stt_kr_citrinet1024_PublicCallCenter_1000H_onnx` | fp32 only | kept |
| `kok` | `kok` | `OpenVoiceOS/ai4bharat-indicconformer-kok-onnx` | - | kept |
| `ks` | `ks` | `OpenVoiceOS/ai4bharat-indicconformer-ks-onnx` | - | kept |
| `ln` | `ln` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-lingala-onnx` | fp32 only | kept |
| `lt` | `lt` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `lv` | `lv` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `mai` | `mai` | `OpenVoiceOS/ai4bharat-indicconformer-mai-onnx` | - | kept |
| `mg` | `mg` | `OpenVoiceOS/misterkissi-whisper-small-malagasy-onnx` | fp32 only | kept |
| `mk` | `mk` | `whisper-base` | - | kept |
| `ml` | `ml` | `OpenVoiceOS/ai4bharat-indicconformer-ml-onnx` | - | kept |
| `mni` | `mni` | `OpenVoiceOS/ai4bharat-indicconformer-mni-onnx` | - | kept |
| `mr` | `mr` | `OpenVoiceOS/ai4bharat-indicconformer-mr-onnx` | - | kept |
| `ms` | `ms` | `whisper-base` | - | kept |
| `mt` | `mt` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `ne` | `ne` | `OpenVoiceOS/ai4bharat-indicconformer-ne-onnx` | - | kept |
| `nn` | `nn` | `whisper-base` | - | kept |
| `no` | `no` | `whisper-base` | - | kept |
| `nyn` | `nyn` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-runyankore-onnx` | fp32 only | kept |
| `or` | `or` | `OpenVoiceOS/ai4bharat-indicconformer-or-onnx` | - | kept |
| `pa` | `pa` | `OpenVoiceOS/ai4bharat-indicconformer-pa-onnx` | - | kept |
| `pl` | `pl` | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pl-onnx` | fp32 only | removed |
| `ro` | `ro` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `ru` | `ru` | `gigaam-v2-rnnt` | - | kept |
| `rw` | `rw` | `OpenVoiceOS/nvidia-rw-conformer-transducer-large-onnx` | - | kept |
| `sa` | `sa` | `OpenVoiceOS/ai4bharat-indicconformer-sa-onnx` | - | kept |
| `sat` | `sat` | `OpenVoiceOS/ai4bharat-indicconformer-sat-onnx` | - | kept |
| `sd` | `sd` | `OpenVoiceOS/ai4bharat-indicconformer-sd-onnx` | - | kept |
| `sk` | `sk` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `sl` | `sl` | `OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-sl-onnx` | - | removed |
| `sn` | `sn` | `OpenVoiceOS/misterkissi-whisper-small-shona-onnx` | fp32 only | kept |
| `sq` | `sq` | `whisper-base` | - | kept |
| `sr` | `sr` | `whisper-base` | - | kept |
| `st` | `st` | `OpenVoiceOS/misterkissi-whisper-small-sesotho-onnx` | fp32 only | kept |
| `sv` | `sv` | `nemo-parakeet-tdt-0.6b-v3` | - | removed |
| `sw` | `sw` | `whisper-base` | - | kept |
| `ta` | `ta` | `OpenVoiceOS/ai4bharat-indicconformer-ta-onnx` | - | kept |
| `te` | `te` | `OpenVoiceOS/ai4bharat-indicconformer-te-onnx` | - | kept |
| `th` | `th` | `whisper-base` | - | kept |
| `tig` | `tig` | `OpenVoiceOS/misterkissi-whisper-small-tigre-onnx` | fp32 only | kept |
| `tl` | `tl` | `OpenVoiceOS/stt-tl-fastconformer-hybrid-large-onnx` | fp32 only | kept |
| `tn` | `tn` | `OpenVoiceOS/misterkissi-whisper-small-setswana-onnx` | fp32 only | kept |
| `tr` | `tr` | `whisper-base` | - | kept |
| `ts` | `ts` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-tsonga-onnx` | fp32 only | kept |
| `uk` | `uk` | `OpenVoiceOS/stt_ua_fastconformer_hybrid_large_pc_onnx` | - | kept |
| `umb` | `umb` | `OpenVoiceOS/misterkissi-whisper-small-umbundu-onnx` | fp32 only | kept |
| `ur` | `ur` | `OpenVoiceOS/ai4bharat-indicconformer-ur-onnx` | - | kept |
| `uz` | `uz` | `OpenVoiceOS/asr-uz-fastconformer-large-onnx` | fp32 only | kept |
| `vai` | `vai` | `OpenVoiceOS/misterkissi-whisper-small-vai-onnx` | fp32 only | kept |
| `vi` | `vi` | `OpenVoiceOS/nvidia-parakeet-ctc-0.6b-vietnamese-onnx` | - | removed |
| `xh` | `xh` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-xhosa-onnx` | fp32 only | kept |
| `xsm` | `xsm` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-kasem-onnx` | fp32 only | kept |
| `zh` | `zh` | `OpenVoiceOS/paraformer-zh-onnx` | - | kept |
| `zh-Hant` | `zh-Hant` | `OpenVoiceOS/paraformer-zh-onnx` | - | kept |
| `zu` | `zu` | `OpenVoiceOS/misterkissi-w2v2-lg-xls-r-300m-zulu-onnx` | fp32 only | kept |

---
[← Prev](configuration.md) · [Home](index.md) · [Next →](models.md)
