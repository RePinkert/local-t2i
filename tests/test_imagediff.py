import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

import numpy as np
from PIL import Image

from at2i import imagediff


def write_png(path, array):
    Image.fromarray(array.astype("uint8")).save(path)


def gradient(width=64, height=48):
    rows = np.linspace(0, 255, height).reshape(height, 1)
    cols = np.linspace(0, 255, width).reshape(1, width)
    gray = (rows + cols) / 2.0
    return np.stack([gray, gray, gray], axis=2)


def test_same_image_is_bit_identical(tmp_path):
    path = tmp_path / "a.png"
    write_png(path, gradient())
    report = imagediff.compare(str(path), str(path))
    assert report["comparable"] is True
    assert report["mae"] == 0.0
    assert report["psnr_db"] == float("inf")
    assert report["within_tolerance"] is True


def test_one_level_noise_stays_inside_tolerance(tmp_path):
    base = gradient()
    rng = np.random.default_rng(7)
    noisy = np.clip(base + rng.normal(0.0, 1.0, base.shape), 0, 255)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    write_png(first, base)
    write_png(second, noisy)
    report = imagediff.compare(str(first), str(second))
    assert report["mae"] <= imagediff.MAE_LIMIT
    assert report["within_tolerance"] is True


def test_different_prompts_fail_the_tolerance(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    write_png(first, gradient())
    write_png(second, np.flip(gradient(), axis=1))
    report = imagediff.compare(str(first), str(second))
    assert report["within_tolerance"] is False
    assert report["mae"] > imagediff.MAE_LIMIT
    assert report["psnr_db"] < imagediff.PSNR_LIMIT_DB


def test_flat_image_is_not_accepted_as_a_real_picture(tmp_path):
    path = tmp_path / "flat.png"
    write_png(path, np.full((32, 32, 3), 12.0))
    report = imagediff.compare(str(path), str(path))
    assert report["non_uniform_first"] is False


def test_size_mismatch_is_reported_not_raised(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    write_png(first, gradient(64, 48))
    write_png(second, gradient(32, 24))
    report = imagediff.compare(str(first), str(second))
    assert report["comparable"] is False
    assert report["within_tolerance"] is False
