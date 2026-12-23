"""``low_memory`` sets the onnxruntime session options of every model load.

``onnx_asr`` is stubbed; ``onnxruntime`` is real, so the options are the ones
that a session would get.
"""
import sys
import unittest
from unittest.mock import MagicMock, patch

_onnx_asr = sys.modules.setdefault("onnx_asr", MagicMock())

from ovos_stt_plugin_onnxasr import OnnxASR  # noqa: E402


def _session_options(**config):
    _onnx_asr.load_model.reset_mock()
    OnnxASR(config={"model": "m", **config})
    return _onnx_asr.load_model.call_args.kwargs["sess_options"]


class TestLowMemory(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIsNone(_session_options())

    def test_on_disables_the_arena_and_the_prepacked_weights(self):
        for value in (True, "true", "1", "yes"):
            with self.subTest(value=value):
                options = _session_options(low_memory=value)
                self.assertFalse(options.enable_cpu_mem_arena)
                self.assertFalse(options.enable_mem_pattern)
                self.assertEqual(
                    options.get_session_config_entry("session.disable_prepacking"), "1")

    def test_a_text_that_means_off_is_off(self):
        for value in (False, "false", "False", "0", "no", "off", ""):
            with self.subTest(value=value):
                self.assertIsNone(_session_options(low_memory=value))

    def test_an_invalid_value_is_off_and_named_in_the_log(self):
        with patch("ovos_stt_plugin_onnxasr.LOG") as log:
            self.assertIsNone(_session_options(low_memory="maybe"))
        self.assertIn("low_memory", log.error.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
