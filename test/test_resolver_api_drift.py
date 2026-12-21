"""Regression tests for an onnx-asr whose resolver internals changed.

onnx-asr 0.13 moved ``Resolver`` out of ``onnx_asr.loader`` and replaced the
name-to-class model type mapping with ``ModelSpec`` objects. The plugin caps
the dependency below that release, because the shims register the extra model
types against the old internals. These tests pin what an environment that
already has the newer onnx-asr gets: registration skips as a whole, nothing
raises, and the built-in model types keep resolving.

Each test gets an onnx-asr of its own: the modules are removed from
``sys.modules`` and imported again, so a test starts from an unpatched
onnx-asr and gives back what it found. No test here downloads a model: a
resolver reads the repository table and the model type table only.
"""
import importlib
import sys
import unittest


def _module_names():
    return [
        name
        for name in sys.modules
        if name in ("onnx_asr", "ovos_stt_plugin_onnxasr")
        or name.startswith("onnx_asr.")
        or name.startswith("ovos_stt_plugin_onnxasr.")
    ]


class ResolverApiDriftTestCase(unittest.TestCase):
    """Gives every test an onnx-asr of its own, and puts back what it found."""

    def setUp(self):
        saved = {name: sys.modules[name] for name in _module_names()}
        self.addCleanup(self._restore, saved)

    @staticmethod
    def _restore(saved):
        for name in _module_names():
            del sys.modules[name]
        sys.modules.update(saved)

    def fresh_onnx_asr(self):
        """Import an unpatched onnx-asr and return its loader module."""
        for name in _module_names():
            del sys.modules[name]
        loader = importlib.import_module("onnx_asr.loader")
        # This must be the installed onnx-asr, never the stub the suite shares.
        self.assertTrue(callable(loader.create_asr_resolver), loader)
        return loader


class TestRegistrationOnUnknownInternals(ResolverApiDriftTestCase):
    def test_ensure_model_types_never_raises(self):
        """The plugin import must not crash on an unsupported onnx-asr.

        Before the guard, the capture fallback read ``loader.Resolver``
        unguarded and raised AttributeError on onnx-asr 0.13, which broke
        every fresh install of the plugin.
        """
        self.fresh_onnx_asr()
        from ovos_stt_plugin_onnxasr._shims import ensure_model_types

        ensure_model_types()
        ensure_model_types()  # a second call is just as safe

    def test_builtin_model_types_keep_resolving(self):
        """Registration only adds; a skip leaves the built-in types working."""
        loader = self.fresh_onnx_asr()
        from ovos_stt_plugin_onnxasr._shims import ensure_model_types

        ensure_model_types()

        resolver = loader.create_asr_resolver("whisper-base")
        self.assertTrue(resolver.repo_id, "whisper-base resolved without a repository")

    def test_the_factory_is_untouched_when_registration_skips(self):
        loader = self.fresh_onnx_asr()
        if hasattr(loader, "Resolver"):
            self.skipTest("the installed onnx-asr still exposes loader.Resolver")
        original = loader.create_asr_resolver
        from ovos_stt_plugin_onnxasr._shims import ensure_model_types

        ensure_model_types()

        self.assertIs(loader.create_asr_resolver, original)


if __name__ == "__main__":
    unittest.main()
