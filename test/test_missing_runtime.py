import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_missing_onnxruntime_names_the_extras():
    code = (
        "import sys; sys.modules['onnxruntime'] = None\n"
        "import ovos_stt_plugin_onnxasr"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT
    )
    assert proc.returncode != 0
    assert "[cpu]" in proc.stderr
    assert "[gpu]" in proc.stderr
