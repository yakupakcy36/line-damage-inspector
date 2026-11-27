"""Load a DeepPCB model whose SHA-256 was obtained from a trusted source."""

import hashlib
import hmac
import os
import re
import stat

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
import skops.io as sio


_MAX_MODEL_BYTES = 128 * 1024 * 1024


class ModelInputError(ValueError):
    """The model file, its expected digest, or its contents are invalid."""


def load_model(
    path: str | os.PathLike[str], *, expected_sha256: str, expected_features: int
) -> tuple[ExtraTreesClassifier, ExtraTreesRegressor]:
    """Verify the exact artifact bytes before granting Skops access to tree state."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(
        r"[0-9a-fA-F]{64}", expected_sha256
    ):
        raise ModelInputError("expected model SHA-256 must be 64 hexadecimal characters")

    # Nonblocking open lets us reject a non-regular file without waiting on a pipe.
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as model_file:
            metadata = os.fstat(model_file.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise ModelInputError("model path must point to a regular file")
            if not 0 < metadata.st_size <= _MAX_MODEL_BYTES:
                raise ModelInputError(f"model file must contain 1 to {_MAX_MODEL_BYTES} bytes")
            data = model_file.read(metadata.st_size + 1)
    except ModelInputError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise ModelInputError(f"cannot read model file {path}") from exc

    if len(data) != metadata.st_size:
        raise ModelInputError("model file size changed while reading")
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_sha256.lower()):
        raise ModelInputError("model SHA-256 does not match the trusted digest")

    # Skops audits types, but the source must be trusted for native tree state.
    try:
        models = sio.loads(data, trusted=["sklearn.tree._tree.Tree"])
    except Exception as exc:
        raise ModelInputError("cannot load model as a supported Skops artifact") from exc

    if type(models) is not tuple or len(models) != 2:
        raise ModelInputError("model must contain a tuple of two estimators")
    classifier, regressor = models
    if type(classifier) is not ExtraTreesClassifier or type(regressor) is not ExtraTreesRegressor:
        raise ModelInputError("model must contain an ExtraTreesClassifier and an ExtraTreesRegressor")

    for estimator in models:
        estimators = getattr(estimator, "estimators_", None)
        if not isinstance(estimators, list) or not estimators:
            raise ModelInputError("both model estimators must be fitted")
        features = getattr(estimator, "n_features_in_", None)
        if not isinstance(features, (int, np.integer)) or features != expected_features:
            raise ModelInputError(f"both model estimators must expect {expected_features} features")

    if (
        not np.array_equal(getattr(classifier, "n_outputs_", None), 1)
        or not np.array_equal(getattr(classifier, "n_classes_", None), 2)
        or not np.array_equal(getattr(classifier, "classes_", None), [False, True])
    ):
        raise ModelInputError("model classifier must use classes False, True in that order")
    if not np.array_equal(getattr(regressor, "n_outputs_", None), 4):
        raise ModelInputError("model regressor must produce four box offsets")

    return classifier, regressor
