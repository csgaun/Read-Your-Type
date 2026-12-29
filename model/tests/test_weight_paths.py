import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))
import api_server
from scripts.dev import configure_weights


class WeightPathTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        for context in (patch.object(api_server, "HERE", self.folder),
                        patch.dict(os.environ, {}, clear=True)):
            context.start()
            self.addCleanup(context.stop)

    def touch(self, name):
        path = self.folder / name
        path.touch()
        return path

    def test_pair_and_fallback(self):
        fallback = self.touch("key_classifier_40_with_nonkey.local.pt")
        classifier = self.touch("key_classifier_39_ensemble.local.pt")
        self.assertEqual(api_server.default_model(), fallback)
        gate = self.touch("key_gate_binary.local.pt")
        self.assertEqual(api_server.default_model(), classifier)
        self.assertEqual(api_server.default_gate(), gate)

    def test_legacy_paths_and_newer_pair(self):
        fallback = self.touch("best.local.pt")
        old = self.touch("best_39.local.pt")
        self.assertEqual(api_server.default_model(), fallback)
        gate = self.touch("key_gate.local.pt")
        self.assertEqual(api_server.default_model(), old)
        self.assertEqual(api_server.default_gate(), gate)
        newer = self.touch("key_classifier_39_ensemble.local.pt")
        self.assertEqual(api_server.default_model(), newer)

    def test_explicit_overrides_survive_launcher_cwd_change(self):
        self.touch("key_gate_binary.local.pt")
        self.touch("key_classifier_39_ensemble.local.pt")
        env = {"KEY_MODEL": "custom.pt", "KEY_GATE_MODEL": "custom_gate.pt"}
        configure_weights(env)
        self.assertEqual(env["KEY_MODEL"], str(Path("custom.pt").resolve()))
        self.assertEqual(env["KEY_GATE_MODEL"], str(Path("custom_gate.pt").resolve()))
        with patch.dict(os.environ, env):
            self.assertEqual(api_server.default_model(), Path(env["KEY_MODEL"]))
            self.assertEqual(api_server.default_gate(), Path(env["KEY_GATE_MODEL"]))

    def test_custom_gate_must_exist_for_automatic_pairing(self):
        classifier = self.touch("key_classifier_39_ensemble.local.pt")
        os.environ["KEY_GATE_MODEL"] = str(self.folder / "external.pt")
        self.assertIsNone(api_server.default_model())
        self.touch("external.pt")
        self.assertEqual(api_server.default_model(), classifier)

    def test_standalone_prefers_new_names(self):
        self.assertIsNone(api_server.default_model())
        self.assertIsNone(api_server.default_gate())
        legacy = self.touch("best.pt")
        legacy_gate = self.touch("key_gate.local.pt")
        self.assertEqual(api_server.default_model(), legacy)
        self.assertEqual(api_server.default_gate(), legacy_gate)
        digits = self.touch("digit_classifier_10.pt")
        gate = self.touch("key_gate_binary.local.pt")
        self.assertEqual(api_server.default_model(), digits)
        self.assertEqual(api_server.default_gate(), gate)
