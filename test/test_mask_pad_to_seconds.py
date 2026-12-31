import gc
import unittest
import weakref
from unittest.mock import MagicMock, patch

import numpy as np


class FakeAdapter:
    """What onnx-asr's adapter does with a numpy waveform: one-clip batch to ``_recognize_batch``."""

    def __init__(self):
        self.batches = []
        self.asr = type("NemoConformerTDT", (), {})()

    def _recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.batches.append((waveforms.copy(), waveforms_len.copy(), kwargs))
        return iter(["transcript"])

    def recognize(self, waveform, sample_rate=16000, **kwargs):
        return next(self._recognize_batch(waveform[None, :], np.array([len(waveform)], dtype=np.int64), **kwargs))


def _audio(samples, sample_rate=16000):
    audio = MagicMock()
    audio.get_np_float32.return_value = np.full(samples, 0.5, dtype=np.float32)
    audio.sample_rate = sample_rate
    return audio


class TestMaskPadToSeconds(unittest.TestCase):
    def _stt(self, asr_rate=None, **cfg):
        adapter = FakeAdapter()
        if asr_rate:
            adapter.asr = type("Asr", (), {"_get_sample_rate": staticmethod(lambda: asr_rate)})()
        import onnx_asr
        previous = onnx_asr.load_model
        onnx_asr.load_model = MagicMock(return_value=adapter)
        self.addCleanup(setattr, onnx_asr, "load_model", previous)
        from ovos_stt_plugin_onnxasr import OnnxASR
        return OnnxASR({"lang": "en", "model": "some-model", **cfg}), adapter

    def test_unset_leaves_the_batch_alone(self):
        stt, adapter = self._stt()
        self.assertIsNone(stt.mask_pad_to_seconds)
        self.assertEqual(stt.execute(_audio(16000), language="en"), "transcript")
        self.assertEqual(adapter.batches[0][0].shape, (1, 16000))

    def test_the_waveform_is_padded_and_the_true_length_is_kept(self):
        stt, adapter = self._stt(mask_pad_to_seconds=4)
        self.assertEqual(stt.execute(_audio(16000), language="en"), "transcript")
        waveforms, lengths, _ = adapter.batches[0]
        self.assertEqual(waveforms.shape, (1, 64000))
        self.assertEqual(lengths.tolist(), [16000])
        self.assertTrue((waveforms[0, :16000] == 0.5).all())
        self.assertFalse(waveforms[0, 16000:].any())

    def test_requests_of_different_lengths_reach_the_model_with_one_shape(self):
        stt, adapter = self._stt(mask_pad_to_seconds=4)
        for samples in (9000, 16000, 31999, 48000, 64000):
            stt.execute(_audio(samples), language="en")
        self.assertEqual({b[0].shape for b in adapter.batches}, {(1, 64000)})
        self.assertEqual([b[1].tolist()[0] for b in adapter.batches], [9000, 16000, 31999, 48000, 64000])

    def test_an_8_khz_model_is_padded_to_the_same_seconds(self):
        # T-One resamples to 8 kHz: 4 seconds are 32000 samples, not 64000.
        stt, adapter = self._stt(asr_rate=8000, mask_pad_to_seconds=4)
        stt.execute(_audio(8000, sample_rate=8000), language="en")
        waveforms, lengths, _ = adapter.batches[0]
        self.assertEqual(waveforms.shape, (1, 32000))
        self.assertEqual(lengths.tolist(), [8000])

    def test_a_16_khz_model_keeps_its_pad(self):
        stt, adapter = self._stt(asr_rate=16000, mask_pad_to_seconds=4)
        stt.execute(_audio(16000), language="en")
        self.assertEqual(adapter.batches[0][0].shape, (1, 64000))

    def test_longer_audio_goes_to_the_next_multiple(self):
        stt, adapter = self._stt(mask_pad_to_seconds=4)
        stt.execute(_audio(64001), language="en")
        self.assertEqual(adapter.batches[0][0].shape, (1, 128000))

    def test_the_model_is_wrapped_once(self):
        stt, adapter = self._stt(mask_pad_to_seconds=2)
        stt.execute(_audio(1000), language="en")
        wrapped = adapter._recognize_batch
        stt.execute(_audio(1000), language="en")
        self.assertIs(adapter._recognize_batch, wrapped)
        self.assertEqual({b[0].shape for b in adapter.batches}, {(1, 32000)})

    def test_a_string_is_read_and_garbage_is_ignored(self):
        self.assertEqual(self._stt(mask_pad_to_seconds="4")[0].mask_pad_to_seconds, 4.0)
        for bad in (0, -1, "x", True, float("inf")):
            with self.subTest(bad=bad):
                self.assertIsNone(self._stt(mask_pad_to_seconds=bad)[0].mask_pad_to_seconds)

    def test_a_model_without_the_batch_entry_point_is_left_alone(self):
        stt, adapter = self._stt(mask_pad_to_seconds=4)
        model = MagicMock(spec=["recognize", "asr"])
        model.recognize.return_value = "transcript"
        stt._mask_padded(model)
        self.assertFalse(hasattr(model, "_ovos_mask_pad_step"))

    def test_an_evicted_model_is_freed_before_the_next_one_loads(self):
        """Its last reference frees it: waiting for the garbage collector would put two models in memory."""
        stt, _ = self._stt(mask_pad_to_seconds=4, max_loaded_models=1)
        import onnx_asr
        loaded, alive_at_load = [], []

        def load(*args, **kwargs):
            alive_at_load.append([ref() is not None for ref in loaded])
            adapter = FakeAdapter()
            loaded.append(weakref.ref(adapter))
            return adapter

        onnx_asr.load_model = MagicMock(side_effect=load)
        # LOG of ovos-utils 0.8.5 keeps the frames of its callers, and so the
        # model, until the collector runs. This test is about the wrapper.
        silent = patch("ovos_stt_plugin_onnxasr.LOG")
        silent.start()
        self.addCleanup(silent.stop)
        if gc.isenabled():
            self.addCleanup(gc.enable)
        gc.disable()
        model = stt.get_model("first-model")[0]
        stt._mask_padded(model)
        self.assertEqual(model.recognize(np.zeros(16000, dtype=np.float32)), "transcript")
        self.assertEqual(model.batches[0][0].shape, (1, 64000))
        del model
        stt.get_model("second-model")
        self.assertEqual(alive_at_load, [[], [False]])
