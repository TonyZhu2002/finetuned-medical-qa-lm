import argparse
import json
import csv
from pathlib import Path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--speed_file",
        type=str,
        required=True,
        help="path to pred_speed.json"
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs/metrics"
    )

    args = parser.parse_args()

    speed_path = Path(args.speed_file)
    out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    with open(speed_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 关键：读取 stages
    stages = data["stages"]

    rows = []

    for model_name, info in stages.items():

        elapsed = info["elapsed_seconds_this_run"]
        sec_per_sample = info["sec_per_sample_this_run"]
        total_samples = info["total_lines_after"]

        selfcheck = info.get("selfcheck", {})

        dtype = selfcheck.get("model_dtype_attr", "")
        device = selfcheck.get("first_param_device", "")
        is_4bit = selfcheck.get("is_loaded_in_4bit", False)

        samples_per_min = 60 / sec_per_sample if sec_per_sample else 0

        rows.append({
            "model": model_name,
            "elapsed_seconds": elapsed,
            "sec_per_sample": sec_per_sample,
            "samples_per_min": samples_per_min,
            "total_samples": total_samples,
            "device": device,
            "dtype": dtype,
            "is_loaded_in_4bit": is_4bit
        })

    out_csv = out_dir / "metrics_efficiency.csv"

    with open(out_csv, "w", newline="", encoding="utf-8") as f:

        fieldnames = [
            "model",
            "elapsed_seconds",
            "sec_per_sample",
            "samples_per_min",
            "total_samples",
            "device",
            "dtype",
            "is_loaded_in_4bit"
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(f"[OK] metrics written to {out_csv}")


if __name__ == "__main__":
    main()