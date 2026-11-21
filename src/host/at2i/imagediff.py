import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from at2i import png
else:
    from . import png

MAE_LIMIT = 2.0 / 255.0
PSNR_LIMIT_DB = 35.0
STDDEV_FLOOR = 0.01


def stats(pixels):
    count = len(pixels)
    if count == 0:
        return 0.0, 0.0
    total = sum(pixels)
    mean = total / count
    variance = sum((value - mean) ** 2 for value in pixels) / count
    return mean, math.sqrt(variance)


def compare(first_path, second_path):
    first_width, first_height, first = png.read_rgb(first_path)
    second_width, second_height, second = png.read_rgb(second_path)
    if (first_width, first_height) != (second_width, second_height):
        return {
            "comparable": False,
            "reason": "shape mismatch %sx%s vs %sx%s"
            % (first_width, first_height, second_width, second_height),
            "within_tolerance": False,
        }
    absolute = 0
    squared = 0
    for left, right in zip(first, second):
        delta = left - right
        absolute += abs(delta)
        squared += delta * delta
    count = len(first)
    mae = absolute / count / 255.0
    mse = squared / count / (255.0 ** 2)
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    _, first_std = stats(first)
    _, second_std = stats(second)
    return {
        "comparable": True,
        "mae": mae,
        "mae_limit": MAE_LIMIT,
        "psnr_db": psnr,
        "psnr_limit_db": PSNR_LIMIT_DB,
        "stddev_first": first_std / 255.0,
        "stddev_second": second_std / 255.0,
        "non_uniform_first": first_std / 255.0 > STDDEV_FLOOR,
        "non_uniform_second": second_std / 255.0 > STDDEV_FLOOR,
        "within_tolerance": bool(mae <= MAE_LIMIT or psnr >= PSNR_LIMIT_DB),
    }


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    report = compare(args.first, args.second)
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(payload)
    return 0 if report.get("within_tolerance") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))