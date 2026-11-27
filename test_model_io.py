import hashlib
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
import skops.io as sio

from model_io import ModelInputError, load_model


class ModelIOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = np.arange(8).reshape(4, 2)
        cls.classifier = ExtraTreesClassifier(n_estimators=1, random_state=19).fit(
            cls.samples, [False, True, False, True]
        )
        cls.regressor = ExtraTreesRegressor(n_estimators=1, random_state=19).fit(
            cls.samples, np.arange(16).reshape(4, 4)
        )

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "pcb.skops"

    def save_models(self, models):
        data = sio.dumps(models)
        self.path.write_bytes(data)
        return data, hashlib.sha256(data).hexdigest()

    def test_loads_the_verified_bytes_with_only_tree_explicitly_trusted(self):
        data, digest = self.save_models((self.classifier, self.regressor))
        with patch("model_io.sio.loads", wraps=sio.loads) as deserialize:
            classifier, regressor = load_model(
                self.path, expected_sha256=digest.upper(), expected_features=2
            )
        deserialize.assert_called_once_with(data, trusted=["sklearn.tree._tree.Tree"])
        np.testing.assert_array_equal(
            classifier.predict_proba(self.samples), self.classifier.predict_proba(self.samples)
        )
        np.testing.assert_array_equal(
            regressor.predict(self.samples), self.regressor.predict(self.samples)
        )

    def test_rejects_bad_digests_before_deserializing(self):
        self.path.write_bytes(b"model")
        with patch("model_io.sio.loads") as deserialize:
            for digest in ("0" * 63, "g" * 64, "0" * 64):
                with self.subTest(digest=digest):
                    with self.assertRaisesRegex(ModelInputError, "SHA-256"):
                        load_model(self.path, expected_sha256=digest, expected_features=2)
        deserialize.assert_not_called()

    def test_rejects_unreadable_empty_and_oversized_files_before_deserializing(self):
        with patch("model_io.sio.loads") as deserialize:
            with self.assertRaisesRegex(ModelInputError, "cannot read"):
                load_model(self.path, expected_sha256="0" * 64, expected_features=2)
            with patch("model_io._MAX_MODEL_BYTES", 4):
                for data in (b"", b"12345"):
                    with self.subTest(data=data):
                        self.path.write_bytes(data)
                        with self.assertRaisesRegex(ModelInputError, "1 to 4 bytes"):
                            load_model(self.path, expected_sha256="0" * 64, expected_features=2)
        deserialize.assert_not_called()

    def test_rejects_a_verified_but_invalid_archive(self):
        data = b"not a Skops archive"
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ModelInputError, "supported Skops"):
            load_model(
                self.path, expected_sha256=hashlib.sha256(data).hexdigest(), expected_features=2
            )

    def test_rejects_incompatible_estimator_pairs(self):
        reversed_classes = copy(self.classifier)
        reversed_classes.classes_ = self.classifier.classes_[::-1].copy()
        single_output = ExtraTreesRegressor(n_estimators=1, random_state=19).fit(
            self.samples, np.arange(4)
        )
        cases = (
            ((self.classifier,), 2, "two estimators"),
            ((self.regressor, self.classifier), 2, "ExtraTreesClassifier"),
            ((ExtraTreesClassifier(), self.regressor), 2, "fitted"),
            ((self.classifier, self.regressor), 3, "3 features"),
            ((reversed_classes, self.regressor), 2, "classes False, True"),
            ((self.classifier, single_output), 2, "four box offsets"),
        )
        for models, expected_features, message in cases:
            with self.subTest(message=message):
                _, digest = self.save_models(models)
                with self.assertRaisesRegex(ModelInputError, message):
                    load_model(self.path, expected_sha256=digest, expected_features=expected_features)
