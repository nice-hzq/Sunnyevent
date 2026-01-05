import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# Ensure repo root on sys.path to resolve `src` package when invoked anywhere
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import project reader
from src.imu_data.reader import Load_lower_rawdata_csv, load_calib_params


DEFAULT_COLUMNS = [
    "Acc_x", "Acc_y", "Acc_z",
    "Gyr_x", "Gyr_y", "Gyr_z",
    "Geo_x", "Geo_y", "Geo_z",
]

DEFAULT_SENSORS = ["S1", "L4", "L5", "L6", "R4", "R5", "R6"]


def _make_fake_csv(dir_path: Path, sensors: List[str], n_rows: int = 500,
                   columns: List[str] = None) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    cols = columns or DEFAULT_COLUMNS
    ts = np.arange(n_rows, dtype=float) / 100.0
    for s in sensors:
        data = {}
        # Optional time column for easier inspection
        data["Time"] = ts
        rng = np.random.default_rng(42 + hash(s) % 10_000)
        for c in cols:
            data[c] = rng.normal(0.0, 1.0, size=n_rows)
        df = pd.DataFrame(data)
        # name with suffix sensor, following pattern *_<SENSOR>.csv
        fname = f"2025_01_01_FAKE_{s}.csv"
        (dir_path / fname).write_text(df.to_csv(index=False), encoding="utf-8")


def _make_fake_calib(dir_path: Path, sensors: List[str]) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for s in sensors:
        # gyro bias
        gyro_bias = {"bias": [0.01, -0.02, 0.005]}
        (dir_path / f"{s}_gyro_bias.json").write_text(
            json.dumps(gyro_bias, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # mag calib (bias + 3x3 matrix A)
        mag_params = {
            "bias": [0.1, -0.1, 0.05],
            "A": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        (dir_path / f"{s}_mag_calib_params.json").write_text(
            json.dumps(mag_params, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _print_array_summary(tag: str, arr: np.ndarray, preview: int = 3) -> None:
    if arr is None:
        print(f"[WARN] {tag}: not found (None)")
        return
    print(f"[OK] {tag}: shape={arr.shape}, dtype={arr.dtype}")
    if arr.size == 0:
        print(f"      empty array")
        return
    # basic NaN report
    n_nans = int(np.isnan(arr).sum()) if arr.dtype.kind in ("f",) else 0
    if n_nans:
        print(f"      NaNs: {n_nans}")
    # preview first rows
    head = arr[:preview]
    with np.printoptions(precision=3, suppress=True):
        print(f"      head:\n{head}")


def main() -> None:
    p = argparse.ArgumentParser(description="Debug reader for IMU CSV/JSON")
    p.add_argument("--data-dir", type=str, required=False, default="Data",
                   help="Directory containing CSV files")
    p.add_argument("--calib-dir", type=str, required=False, default=None,
                   help="Directory containing calibration JSON files")
    p.add_argument("--columns", type=str, default=",".join(DEFAULT_COLUMNS),
                   help="Comma-separated columns to read from CSV")
    p.add_argument("--make-fake", action="store_true",
                   help="Generate fake CSV/JSON into the given directories before reading")
    p.add_argument("--rows", type=int, default=300, help="Rows for fake data")
    p.add_argument("--preview", type=int, default=3, help="Preview rows to print")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    calib_dir = Path(args.calib_dir) if args.calib_dir else None
    columns = [c.strip() for c in args.columns.split(",") if c.strip()]

    if args.make-fake:
        print(f"[GEN] generating fake data in {data_dir} and calib in {calib_dir or (data_dir.parent / 'calib_json')}")
        _make_fake_csv(data_dir, DEFAULT_SENSORS, n_rows=args.rows, columns=columns)
        if calib_dir is None:
            calib_dir = data_dir.parent / "calib_json"
        _make_fake_calib(calib_dir, ["S1", "R6", "L6"])  # minimal set used downstream

    if not data_dir.exists():
        raise SystemExit(f"CSV data dir not found: {data_dir}")

    # Show newest files and inferred suffixes for quick sanity check
    csvs = [p for p in data_dir.glob("*.csv")]
    if not csvs:
        print(f"[WARN] no CSV files in {data_dir}")
    else:
        csvs_sorted = sorted(csvs, key=lambda p: p.stat().st_mtime, reverse=True)
        print("[INFO] newest CSV files (top 7) and inferred tags:")
        for pth in csvs_sorted[:7]:
            stem = pth.stem
            suffix = stem.split("_")[-1]
            print(f"  {pth.name}  ->  tag='{suffix}'")

    # Read CSVs via project function
    try:
        arr_S1, arr_L4, arr_L5, arr_L6, arr_R4, arr_R5, arr_R6 = Load_lower_rawdata_csv(str(data_dir), columns)
    except Exception as e:
        raise SystemExit(f"Load_lower_rawdata_csv failed: {e}")

    print("[SUMMARY] CSV arrays")
    _print_array_summary("S1", arr_S1, args.preview)
    _print_array_summary("L4", arr_L4, args.preview)
    _print_array_summary("L5", arr_L5, args.preview)
    _print_array_summary("L6", arr_L6, args.preview)
    _print_array_summary("R4", arr_R4, args.preview)
    _print_array_summary("R5", arr_R5, args.preview)
    _print_array_summary("R6", arr_R6, args.preview)

    if calib_dir and calib_dir.exists():
        try:
            gyro_biases, mag_biases, mag_scales = load_calib_params(str(calib_dir))
        except Exception as e:
            raise SystemExit(f"load_calib_params failed: {e}")
        print("[SUMMARY] calib JSON keys")
        print(f"  gyro_biases: {sorted(gyro_biases.keys())}")
        print(f"  mag_biases:  {sorted(mag_biases.keys())}")
        print(f"  mag_scales:  {sorted(mag_scales.keys())}")
    else:
        print("[INFO] calib dir not provided or not found; skipping JSON check")


if __name__ == "__main__":
    main()
