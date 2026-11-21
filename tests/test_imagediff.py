import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))

import pytest

from at2i import imagediff
from at2i import png


def write_png(path, width, height, pixels):
    png.write_rgb(path, width, height, bytes(pixels))


def gradient(width=64, height=48):
    pixels = bytearray()
    for row in range(height):
        for column in range(width):
            value = int((row / max(1, height - 1) + column / max(1, width - 1)) * 127.5)
            value = max(0, min(255, value))
            pixels += bytes((value, value, value))
    return pixels


def test_same_image_is_bit_identical(tmp_path):
    path = tmp_path / "a.png"
    write_png(path, 64, 48, gradient())
    report = imagediff.compare(str(path), str(path))
    assert report["comparable"] is True
    assert report["mae"] == 0.0
    assert report["psnr_db"] == float("inf")
    assert report["within_tolerance"] is True


def test_one_level_noise_stays_inside_tolerance(tmp_path):
    base = gradient()
    noisy = bytearray(base)
    for index in range(0, len(noisy), 7):
        noisy[index] = min(255, noisy[index] + 1)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    write_png(first, 64, 48, base)
    write_png(second, 64, 48, noisy)
    report = imagediff.compare(str(first), str(second))
    assert report["mae"] <= imagediff.MAE_LIMIT
    assert report["within_tolerance"] is True


def test_different_prompts_fail_the_tolerance(tmp_path):
    base = gradient()
    flipped = bytearray(base)
    stride = 64 * 3
    for row in range(48):
        line = base[row * stride:(row + 1) * stride]
        pixels = [line[index:index + 3] for index in range(0, stride, 3)]
        mirrored = bytearray()
        for pixel in reversed(pixels):
            mirrored += pixel
        flipped[row * stride:(row + 1) * stride] = mirrored
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    write_png(first, 64, 48, base)
    write_png(second, 64, 48, flipped)
    report = imagediff.compare(str(first), str(second))
    assert report["within_tolerance"] is False
    assert report["mae"] > imagediff.MAE_LIMIT
    assert report["psnr_db"] < imagediff.PSNR_LIMIT_DB


def test_flat_image_is_not_accepted_as_a_real_picture(tmp_path):
    path = tmp_path / "flat.png"
    write_png(path, 32, 32, bytes([12] * (32 * 32 * 3)))
    report = imagediff.compare(str(path), str(path))
    assert report["non_uniform_first"] is False


def test_size_mismatch_is_reported_not_raised(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    write_png(first, 64, 48, gradient(64, 48))
    write_png(second, 32, 24, gradient(32, 24))
    report = imagediff.compare(str(first), str(second))
    assert report["comparable"] is False
    assert report["within_tolerance"] is False


def test_a_png_written_here_reads_back_identical(tmp_path):
    path = tmp_path / "roundtrip.png"
    pixels = gradient()
    write_png(path, 64, 48, pixels)
    width, height, decoded = png.read_rgb(path)
    assert (width, height) == (64, 48)
    assert decoded == bytes(pixels)


def test_a_png_with_rgba_is_read_as_rgb(tmp_path):
    path = tmp_path / "rgba.png"
    import struct
    import zlib

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    raw = bytearray()
    for _ in range(4):
        raw.append(0)
        raw += bytes((10, 20, 30, 255)) * 4
    data = (
        png.SIGNATURE
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(data)
    width, height, decoded = png.read_rgb(path)
    assert (width, height) == (4, 4)
    assert decoded == bytes((10, 20, 30)) * 16