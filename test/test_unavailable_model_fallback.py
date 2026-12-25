import time
import unittest
from unittest.mock import MagicMock

import numpy as np


def _adapter(asr_class_name="NemoConformerTDT"):
    adapter = MagicMock()
    adapter.asr = type(asr_class_name, (), {})()
    adapter.recognize = MagicMock(return_value="transcript")
    return adapter


def _audio():
    audio = MagicMock()
    audio.get_np_float32.return_value = np.zeros(16000, dtype=np.float32)
    audio.sample_rate = 16000
    return audio


CFG = {
    "lang": "en",
    "model": "default-model",
    "lang2model": {"ru": "broken-model"},
}


class TestUnavailableModelFallback(unittest.TestCase):
    def _stt(self, cfg, broken=("broken-model",)):
        def _load(model_id, *a, **kw):
            if model_id in broken:
                raise RuntimeError("download failed")
            return _adapter()

        load = MagicMock(side_effect=_load)
        import onnx_asr
        previous = onnx_asr.load_model
        onnx_asr.load_model = load
        self.addCleanup(setattr, onnx_asr, "load_model", previous)
        from ovos_stt_plugin_onnxasr import OnnxASR
        return OnnxASR(dict(cfg)), load

    def test_unavailable_language_model_falls_back_to_default(self):
        stt, _ = self._stt(CFG)
        # ru routes to a model that cannot be loaded; the language must still
        # be served rather than the request failing.
        self.assertEqual(stt.execute(_audio(), language="ru"), "transcript")
        self.assertIn("default-model", stt._models)
        self.assertNotIn("broken-model", stt._models)

    def test_failed_model_is_not_retried(self):
        stt, load = self._stt(CFG)
        stt.execute(_audio(), language="ru")
        calls_after_first = load.call_count
        stt.execute(_audio(), language="ru")
        # the broken model must not be attempted a second time
        self.assertEqual(load.call_count, calls_after_first)

    def test_default_model_failure_is_raised(self):
        stt, _ = self._stt(CFG, broken=("broken-model", "other"))
        stt._failed_models["default-model"] = time.monotonic()
        with self.assertRaises(RuntimeError):
            stt.execute(_audio(), language="ru")

    def test_failed_model_is_retried_after_the_cool_down(self):
        import ovos_stt_plugin_onnxasr as plugin
        attempts = []

        def _load(model_id, *a, **kw):
            attempts.append(model_id)
            if model_id == "ru-model" and attempts.count("ru-model") == 1:
                raise RuntimeError("transient")
            return _adapter()

        import onnx_asr
        previous = onnx_asr.load_model
        onnx_asr.load_model = _load
        self.addCleanup(setattr, onnx_asr, "load_model", previous)
        stt = plugin.OnnxASR({"lang": "en", "model": "default-model",
                              "lang2model": {"ru": "ru-model"}})
        stt.execute(_audio(), language="ru")
        self.assertNotIn("ru-model", stt._models)
        stt._failed_models["ru-model"] -= plugin.FAILED_MODEL_RETRY_SECONDS
        stt.execute(_audio(), language="ru")
        self.assertIn("ru-model", stt._models)
        self.assertEqual(attempts.count("ru-model"), 2)
        self.assertNotIn("ru-model", stt._failed_models)

    def test_concurrent_first_requests_load_the_model_once(self):
        import threading
        loads = []

        def _load(model_id, *a, **kw):
            loads.append(model_id)
            time.sleep(0.3)
            return _adapter()

        import onnx_asr
        previous = onnx_asr.load_model
        onnx_asr.load_model = _load
        self.addCleanup(setattr, onnx_asr, "load_model", previous)
        from ovos_stt_plugin_onnxasr import OnnxASR
        stt = OnnxASR({"lang": "en", "model": "default-model",
                       "lang2model": {"ru": "ru-model"}})
        barrier = threading.Barrier(2)

        def _request():
            barrier.wait()
            stt.execute(_audio(), language="ru")

        threads = [threading.Thread(target=_request) for _ in range(2)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(loads.count("ru-model"), 1)
        self.assertEqual(stt._failed_models, {})


if __name__ == "__main__":
    unittest.main()
