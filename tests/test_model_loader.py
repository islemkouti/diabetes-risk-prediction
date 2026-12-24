import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src import model_loader as loader
from tests.support import models, THRESHOLDS, COLUMNS


class Loader(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.metadata = root / "model_metadata.json"
        self.manifest = json.loads((loader.MODELS / self.metadata.name).read_text())
        self.artifact = root / "model_A.joblib"
        # Dummy bytes are never deserialized. Only the trusted real exports are loaded.
        self.artifact.write_bytes(b"fixture")
        self.manifest["sha256"]["A"] = hashlib.sha256(b"fixture").hexdigest()
        self.save()

    def save(self):
        self.metadata.write_text(json.dumps(self.manifest), encoding="utf8")

    def reject(self, error=RuntimeError, bundle=None):
        with patch.object(loader, "MODELS", self.metadata.parent), patch.object(
            loader.joblib, "load", return_value=bundle
        ) as deserialize:
            with self.assertRaises(error):
                loader.load_models()
            self.assertEqual(deserialize.call_count, int(bundle is not None))

    def test_corrected_exports(self):
        self.assertEqual(set(models()), {"A", "B"})
        for s, bundle in models().items():
            self.assertEqual(bundle["scenario"], s)
            self.assertEqual(bundle["feature_columns"], COLUMNS[s])
            self.assertEqual(bundle["threshold"], THRESHOLDS[s])
            self.assertEqual(bundle["strategy"], "class_age")
            self.assertEqual(bundle["calibration_method"], "logit_sigmoid")

    def test_missing_artifact(self):
        self.artifact.unlink()
        self.reject(FileNotFoundError)

    def test_corruption_before_deserialization(self):
        self.artifact.write_bytes(b"corrupt")
        self.reject()

    def test_wrong_digest(self):
        self.manifest["sha256"]["A"] = "0" * 64
        self.save()
        self.reject()

    def test_missing_metadata(self):
        self.metadata.unlink()
        self.reject(FileNotFoundError)

    def test_invalid_metadata(self):
        self.metadata.write_text("{")
        self.reject(json.JSONDecodeError)

    def test_python_patch_version(self):
        with patch.object(loader.platform, "python_version", return_value="3.14.5"):
            self.reject()

    def test_dependency_versions(self):
        for name in self.manifest["packages"]:
            with self.subTest(package=name), patch.object(
                loader, "version", side_effect=lambda k: "bad" if k == name else self.manifest["packages"][k]
            ):
                self.reject()

    def test_manifest_threshold(self):
        self.manifest["models"][0]["threshold"] = 0.5
        self.save()
        self.reject()

    def test_bundle_contract(self):
        for key, invalid in [
            ("scenario", "B"), ("scenario", "X"), ("strategy", "other"),
            ("feature_columns", COLUMNS["A"][::-1]), ("threshold", -1),
            ("threshold", 1.1), ("threshold", 0.5), ("calibration_method", "other"),
            ("probability_clip", 0), ("probability_clip", 0.5), ("probability_clip", float("nan")),
        ]:
            with self.subTest(field=key, value=invalid):
                self.reject(bundle={**models()["A"], key: invalid})
