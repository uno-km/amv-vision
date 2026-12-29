# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Guesses of the pattern search must not be reported as detected faces."""
from unittest.mock import patch

import numpy as np
import pytest

from amv_vision.detect import haar

IMAGE = np.zeros((64, 64, 3), dtype=np.uint8)


def test_no_face_of_the_neural_detector_is_no_face():
    with patch("amv_vision.detect.neural.NeuralFaceDetector") as neural, \
         patch.object(haar, "HaarCascadeDetector", side_effect=AssertionError("pattern search used")):
        neural.return_value.detect.return_value = []
        assert haar.detect_faces(IMAGE) == []


def test_requested_neural_detector_that_is_missing_is_an_error():
    with patch("amv_vision.detect.neural.NeuralFaceDetector", side_effect=RuntimeError("no onnxruntime")):
        with pytest.raises(RuntimeError, match="no onnxruntime"):
            haar.detect_faces(IMAGE, backend="neural")


def test_auto_fallback_says_that_these_are_candidates(caplog):
    with patch("amv_vision.detect.neural.NeuralFaceDetector", side_effect=RuntimeError("no onnxruntime")):
        found = haar.detect_faces(IMAGE)
    assert all(d.class_name == "face_candidate" for d in found)
    assert "often not faces" in caplog.text
