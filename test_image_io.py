import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from image_io import read_image, read_image_pair


class ImageInputTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_png(self, name, image):
        path = self.root / name
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        return path

    def test_reads_matching_grayscale_images(self):
        image = np.arange(32 * 48, dtype=np.uint8).reshape(32, 48)
        reference = self.write_png("reference.png", image)
        sample = self.write_png("sample.png", image)
        decoded_reference, decoded_sample = read_image_pair(reference, sample)
        np.testing.assert_array_equal(decoded_reference, image)
        np.testing.assert_array_equal(decoded_sample, image)

    def test_rejects_mismatched_pair(self):
        reference = self.write_png("reference.png", np.zeros((32, 48), dtype=np.uint8))
        sample = self.write_png("sample.png", np.zeros((48, 32), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "same dimensions"):
            read_image_pair(reference, sample)

    def test_rejects_invalid_format(self):
        path = self.root / "not-an-image.png"
        path.write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "readable JPEG, PNG or BMP"):
            read_image(path)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFOs")
    def test_baseline_cli_rejects_a_fifo_without_waiting_for_a_writer(self):
        path = self.root / "image.png"
        os.mkfifo(path)
        cli = Path(__file__).with_name("inspection.py")
        result = subprocess.run(
            [sys.executable, str(cli), str(path), str(path)],
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("regular file", result.stderr)

    def test_rejects_oversized_header_without_decoding(self):
        path = self.write_png("large.png", np.zeros((32, 4097), dtype=np.uint8))
        with patch("image_io.cv2.imdecode") as decode:
            with self.assertRaisesRegex(ValueError, "dimensions out of range"):
                read_image(path)
            decode.assert_not_called()
