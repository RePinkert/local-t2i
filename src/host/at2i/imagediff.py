import argparse
import json
import math
import sys

import numpy as np
from PIL import Image

MAE_LIMIT = 2.0 / 255.0
PSNR_LIMIT_DB = 35.0
STDDEV_FLOOR = 0.01


def load(path):
    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.float64) / 255.0


def compare(first_path, second_path):
    first = load(first_path)
    second = load(second_path)
    if first.shape != second.shape:
        return {
            "comparable": False,
            "reason": "shape mismatch %s vs %s" % (first.shape, second.shape),
            "within_tolerance": False,
        }
    delta = first - second
    mae = float(np.abs(delta).mean())
    mse = float((delta ** 2).mean())
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    first_std = float(first.std())
    second_std = float(second.std())
    return {
        "comparable": True,
        "mae": mae,
        "mae_limit": MAE_LIMIT,
        "psnr_db": psnr,
        "psnr_limit_db": PSNR_LIMIT_DB,
        "stddev_first": first_std,
        "stddev_second": second_std,
        "non_uniform_first": first_std > STDDEV_FLOOR,
        "non_uniform_second": second_std > STDDEV_FLOOR,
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
