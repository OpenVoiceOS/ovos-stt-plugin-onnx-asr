"""Tests for execution-provider (CPU/GPU) selection in OnnxASR.

``onnx_asr`` is stubbed so these run without the heavy onnxruntime dep; we
only exercise the plugin's config -> providers wiring and what gets passed to
``onnx_asr.load_model``.
"""
import sys
import unittest
from unittest.mock import MagicMock, patch

# stub the heavy backend before importing the plugin; setdefault returns the
# already-installed stub when another test module got there first, so we always
# hold the same object the plugin module is bound to
_onnx_asr = sys.modules.setdefault("onnx_asr", MagicMock())

from ovos_stt_plugin_onnxasr import OnnxASR  # noqa: E402


def _make(config):
    _onnx_asr.load_model.reset_mock()
    plugin = OnnxASR(config=config)
    return plugin, _onnx_asr.load_model.call_args


class TestProviders(unittest.TestCase):
    def test_default_is_none(self):
        plugin, call = _make({"model": "m"})
        self.assertIsNone(plugin._get_providers())
        self.assertIsNone(call.kwargs.get("providers"))

    def test_use_cuda_selects_cuda_with_cpu_fallback(self):
        plugin, call = _make({"model": "m", "use_cuda": True})
        self.assertEqual(plugin._get_providers(),
                         ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(call.kwargs.get("providers"),
                         ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def test_explicit_providers_take_precedence(self):
        plugin, _ = _make({"model": "m", "use_cuda": True,
                           "providers": ["TensorrtExecutionProvider"]})
        self.assertEqual(plugin._get_providers(),
                         ["TensorrtExecutionProvider"])

    def test_quantization_and_model_forwarded(self):
        _, call = _make({"model": "nemo-parakeet-tdt-0.6b-v3",
                         "quantization": "int8"})
        self.assertEqual(call.args[0], "nemo-parakeet-tdt-0.6b-v3")
        self.assertEqual(call.kwargs.get("quantization"), "int8")

    def test_provider_options_attach_to_their_provider(self):
        plugin, call = _make({"model": "m", "use_cuda": True,
                              "provider_options": {"CUDAExecutionProvider":
                                                   {"cudnn_conv_algo_search": "HEURISTIC"}}})
        expected = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider"]
        self.assertEqual(plugin._get_providers(), expected)
        self.assertEqual(call.kwargs.get("providers"), expected)

    def test_provider_options_also_work_with_explicit_providers(self):
        plugin, _ = _make({"model": "m",
                           "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                           "provider_options": {"CUDAExecutionProvider":
                                                {"cudnn_conv_algo_search": "DEFAULT",
                                                 "cudnn_conv_use_max_workspace": False}}})
        self.assertEqual(plugin._get_providers(),
                         [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT",
                                                     "cudnn_conv_use_max_workspace": "0"}),
                          "CPUExecutionProvider"])

    def test_a_pair_written_as_a_list_becomes_a_tuple(self):
        """JSON has no tuples: ``[name, options]`` in ``providers`` is the pair onnxruntime wants."""
        plugin, _ = _make({"model": "m",
                           "providers": [["CUDAExecutionProvider", {"device_id": 0}],
                                         "CPUExecutionProvider"]})
        self.assertEqual(plugin._get_providers(),
                         [("CUDAExecutionProvider", {"device_id": "0"}), "CPUExecutionProvider"])

    def test_options_of_a_provider_that_is_not_listed_are_ignored(self):
        plugin, _ = _make({"model": "m", "use_cuda": True,
                           "provider_options": {"TensorrtExecutionProvider": {"x": 1}}})
        self.assertEqual(plugin._get_providers(),
                         ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def test_invalid_provider_options_are_ignored(self):
        plugin, _ = _make({"model": "m", "use_cuda": True, "provider_options": ["nope"]})
        self.assertEqual(plugin._get_providers(),
                         ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def test_provider_options_without_providers_do_nothing(self):
        plugin, _ = _make({"model": "m",
                           "provider_options": {"CUDAExecutionProvider": {"device_id": 0}}})
        self.assertIsNone(plugin._get_providers())

    def test_options_that_are_not_a_map_are_reported_and_ignored(self):
        cuda = "CUDAExecutionProvider"
        for config in ({"use_cuda": True, "provider_options": {cuda: "HEURISTIC"}},
                       {"providers": [[cuda, "HEURISTIC"], "CPUExecutionProvider"]}):
            with self.subTest(config=config), patch("ovos_stt_plugin_onnxasr.LOG") as log:
                plugin, _ = _make({"model": "m", **config})
                log.error.reset_mock()
                self.assertEqual(plugin._get_providers(), [cuda, "CPUExecutionProvider"])
                log.error.assert_called_once()
                message = log.error.call_args.args[0]
                self.assertIn(cuda, message)
                self.assertIn("'HEURISTIC'", message)

    def test_invalid_inline_options_leave_the_configured_ones(self):
        plugin, _ = _make({"model": "m",
                           "providers": [["CUDAExecutionProvider", "HEURISTIC"]],
                           "provider_options": {"CUDAExecutionProvider": {"device_id": 1}}})
        self.assertEqual(plugin._get_providers(), [("CUDAExecutionProvider", {"device_id": "1"})])

    def test_an_entry_without_a_provider_name_is_reported_and_skipped(self):
        for entry in ([], None, "", [None, {}], {"CUDAExecutionProvider": {}}):
            with self.subTest(entry=entry), patch("ovos_stt_plugin_onnxasr.LOG") as log:
                plugin, _ = _make({"model": "m", "providers": [entry, "CPUExecutionProvider"]})
                log.error.reset_mock()
                self.assertEqual(plugin._get_providers(), ["CPUExecutionProvider"])
                log.error.assert_called_once()
                self.assertIn(repr(entry), log.error.call_args.args[0])

    def test_only_unusable_entries_leave_the_default(self):
        plugin, _ = _make({"model": "m", "providers": [[]]})
        self.assertIsNone(plugin._get_providers())


if __name__ == "__main__":
    unittest.main()
