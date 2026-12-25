"""The model for the plugin's own language is the one that loads at startup.

A model that cannot be loaded does not stop the plugin: it starts with the
default model, as a request for that language would get it.
"""
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import ovos_stt_plugin_onnxasr as plugin
from ovos_stt_plugin_onnxasr.defaults import DEFAULT_CPU_MODEL, DEFAULT_MODEL

PORTUGUESE = "OpenVoiceOS/yuriyvnv-parakeet-tdt-0.6b-pt-onnx"


def _audio():
    audio = MagicMock(sample_rate=16000)
    audio.get_np_float32.return_value = np.zeros(16000, dtype=np.float32)
    return audio


class TestStartupModel(unittest.TestCase):
    def setUp(self):
        self.asked = []             # each model id that onnx-asr was asked for
        self.broken = set()
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        for name in [n for n in os.environ if n.startswith("ONNX_ASR_DEFAULT_")]:
            del os.environ[name]
        loader = patch("onnx_asr.load_model", self._load_model)
        loader.start()
        self.addCleanup(loader.stop)

    def _load_model(self, model_id, **kwargs):
        self.asked.append(model_id)
        if model_id in self.broken:
            raise OSError(f"unreachable {model_id}")
        model = MagicMock()
        model.asr = type("NemoConformerTDT", (), {})()
        model.recognize.return_value = model_id
        return model

    def test_startup_loads_the_model_of_the_first_request_and_no_other(self):
        cases = {
            "lang2model": ({"lang": "en-US", "lang2model": {"en": "english"}}, "english"),
            "lang2model, cpu only": ({"lang": "en-US", "cpu_models_only": True,
                                      "lang2model": {"en": "english"}}, "english"),
            "model and lang2model": ({"lang": "en-US", "model": "mine",
                                      "lang2model": {"en": "english"}}, "english"),
            "lang2model for another language": ({"lang": "en-US", "model": "mine",
                                                "lang2model": {"ru": "russian"}}, "mine"),
            "model": ({"lang": "pt-PT", "model": "mine"}, "mine"),
            "registry": ({"lang": "pt-PT"}, PORTUGUESE),
            "no model for the language": ({"lang": "tlh"}, DEFAULT_MODEL),
            "no model for the language, cpu only": ({"lang": "tlh", "cpu_models_only": True},
                                                    DEFAULT_CPU_MODEL),
        }
        for name, (config, expected) in cases.items():
            with self.subTest(name):
                self.asked.clear()
                stt = plugin.OnnxASR(config)
                self.assertEqual(self.asked, [expected])
                self.assertEqual(stt.execute(_audio()), expected)
                self.assertEqual(self.asked, [expected])

    def test_an_environment_variable_names_the_startup_model(self):
        os.environ["ONNX_ASR_DEFAULT_PT"] = "from-the-environment"
        plugin.OnnxASR({"lang": "pt-PT"})
        self.assertEqual(self.asked, ["from-the-environment"])

    def test_a_startup_model_that_cannot_be_loaded_gives_the_default_model(self):
        cases = {
            "registry": ({"lang": "pt-PT"}, PORTUGUESE, DEFAULT_MODEL),
            "lang2model": ({"lang": "en-US", "lang2model": {"en": "english"}},
                           "english", DEFAULT_MODEL),
            "model and lang2model": ({"lang": "en-US", "model": "mine",
                                      "lang2model": {"en": "english"}}, "english", "mine"),
        }
        for name, (config, wanted, default) in cases.items():
            with self.subTest(name):
                self.asked.clear()
                self.broken = {wanted}
                with patch.object(plugin.LOG, "error") as error:
                    stt = plugin.OnnxASR(config)
                self.assertEqual(self.asked, [wanted, default])
                self.assertEqual(list(stt._models), [default])
                self.assertTrue(any(f"unreachable {wanted}" in call.args[0]
                                    for call in error.call_args_list))
                # the failure is on record: the first request does not repeat it
                self.assertEqual(stt.execute(_audio()), default)
                self.assertEqual(self.asked, [wanted, default])

    def test_the_startup_model_is_tried_again_after_the_cool_down(self):
        self.broken = {"english"}
        stt = plugin.OnnxASR({"lang": "en-US", "lang2model": {"en": "english"}})
        self.broken.clear()
        stt._failed_models["english"] -= plugin.FAILED_MODEL_RETRY_SECONDS
        self.assertEqual(stt.execute(_audio()), "english")

    def test_a_default_model_that_cannot_be_loaded_is_raised(self):
        self.broken = {"mine"}
        with self.assertRaisesRegex(OSError, "unreachable mine"):
            plugin.OnnxASR({"lang": "en-US", "model": "mine"})
        self.assertEqual(self.asked, ["mine"])

    def test_when_both_models_fail_the_error_of_the_default_is_raised(self):
        self.broken = {"english", "mine"}
        with self.assertRaisesRegex(OSError, "unreachable mine"):
            plugin.OnnxASR({"lang": "en-US", "model": "mine",
                            "lang2model": {"en": "english"}})
        self.assertEqual(self.asked, ["english", "mine"])


if __name__ == "__main__":
    unittest.main()
