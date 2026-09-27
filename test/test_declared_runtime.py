"""The plugin must declare a runtime it can load a model with.

`onnx_asr` puts `onnxruntime` behind the extra `cpu` and `huggingface-hub`
behind the extra `hub`. A bare `onnx_asr` requirement therefore installs
`numpy` and nothing else, and the plugin raises `ModuleNotFoundError: No
module named 'onnxruntime'` on the first model load, then the same for
`huggingface_hub` after that one is added by hand. Both extras are needed:
every model in the registry resolves from the Hub.

The requirement is read from the file rather than from the installed
metadata, so the test states what this repository declares and does not pass
because the test environment happens to hold the packages.
"""
import unittest
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def _requirement(name):
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip().lower() == name:
            return line
    return None


class TestDeclaredRuntime(unittest.TestCase):

    def test_onnx_asr_is_declared(self):
        self.assertIsNotNone(_requirement("onnx_asr"),
                             "requirements.txt declares no onnx_asr")

    def test_it_asks_for_the_cpu_and_hub_extras(self):
        req = _requirement("onnx_asr")
        extras = req[req.index("[") + 1:req.index("]")].split(",") if "[" in req else []
        extras = {e.strip() for e in extras}
        self.assertIn("cpu", extras,
                      f"{req!r} pulls no onnxruntime, so no model can load")
        self.assertIn("hub", extras,
                      f"{req!r} pulls no huggingface-hub, so no model can be fetched")

    def test_it_does_not_ask_for_the_gpu_extra(self):
        # onnxruntime and onnxruntime-gpu install the same module, and the CPU
        # one hides the GPU one, so a requirement that pulls both would take
        # CUDA away from every GPU deployment with no error.
        req = _requirement("onnx_asr")
        self.assertNotIn("gpu", req)
