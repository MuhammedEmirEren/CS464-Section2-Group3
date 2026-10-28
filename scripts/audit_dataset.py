"""Inspect RecGym no modifying, sorting, or normalizing its recordings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SENSORS = ["A_x", "A_y", "A_z", "G_x", "G_y", "G_z", "C_1"]
KEYS = ["Subject", "Position", "Session"]
METADATA = KEYS + ["Workout"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/raw/RecGym.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/audit"),
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        raise SystemExit(f"Dataset not found: {args.csv}")

    print(f"Reading {args.csv} ...", flush=True)

    df = pd.read_csv(
        args.csv,
        dtype={column: "string" for column in METADATA},
        keep_default_na=False,
        skip_blank_lines=False,
        low_memory=False,
    )

    required = set(METADATA + SENSORS)
    missing = required - set(df.columns)

    if missing:
        raise SystemExit(f"Required columns missing: {sorted(missing)}")

    if df.empty:
        raise SystemExit("The dataset contains no samples.")

    # Class distribution, preserving Null as an ordinary activity label.
    class_counts = (
        df["Workout"]
        .value_counts(dropna=False)
        .rename("samples")
        .to_frame()
    )
    class_counts.index.name = "Workout"
    class_counts["percent"] = 100 * class_counts["samples"] / len(df)


    blank_metadata = {
        column: int(
            df[column].str.strip().eq("").fillna(True).sum()
        )
        for column in METADATA
    }

    whitespace_metadata = {
        column: int(
            df[column]
            .ne(df[column].str.strip())
            .fillna(False)
            .sum()
        )
        for column in METADATA
    }

    invalid_ids = {}

    for column in ["Subject", "Session"]:
        values = pd.to_numeric(
            df[column], errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)

        valid = (
            np.isfinite(values)
            & (values >= 1)
            & (values == np.floor(values))
        )
        invalid_ids[column] = int((~valid).sum())

    sensor_rows = []
    invalid_sensor_rows = np.zeros(len(df), dtype=bool)

    for channel in SENSORS:
        values = pd.to_numeric(
            df[channel], errors="coerce"
        ).to_numpy(dtype=np.float64, na_value=np.nan)

        finite = np.isfinite(values)
        invalid_sensor_rows |= ~finite
        good = values[finite]

        sensor_rows.append({
            "channel": channel,
            "invalid_samples": int((~finite).sum()),
            "min": float(good.min()) if good.size else None,
            "max": float(good.max()) if good.size else None,
            "mean": float(good.mean()) if good.size else None,
            "std": float(good.std(ddof=0)) if good.size else None,
        })

    sensor_stats = pd.DataFrame(sensor_rows)

    block_start = df[KEYS].ne(df[KEYS].shift()).any(axis=1)
    block_start.iloc[0] = True

    recordings = df.groupby(
        KEYS, sort=False, dropna=False
    ).agg(
        samples=("Workout", "size"),
        activity_classes=("Workout", "nunique"),
    )

    block_counts = (
        df.loc[block_start]
        .groupby(KEYS, sort=False, dropna=False)
        .size()
    )

    recordings["contiguous_blocks"] = block_counts
    repeated = recordings["contiguous_blocks"] > 1

    coverage = (
        df.groupby(KEYS + ["Workout"], sort=False, dropna=False)
        .size()
        .rename("samples")
    )

    with args.csv.open("rb") as handle:
        dataset_hash = hashlib.file_digest(
            handle, "sha256"
        ).hexdigest()

    summary = {
        "source_file": args.csv.name,
        "sha256": dataset_hash,
        "rows": len(df),
        "columns": df.columns.tolist(),
        "subject_ids": sorted(
            df["Subject"].fillna("<MISSING>").unique().tolist()
        ),
        "session_ids": sorted(
            df["Session"].fillna("<MISSING>").unique().tolist()
        ),
        "positions": sorted(
            df["Position"].fillna("<MISSING>").unique().tolist()
        ),
        "activity_classes": int(
            df["Workout"].nunique(dropna=False)
        ),
        "recording_keys": len(recordings),
        "contiguous_recording_blocks": int(block_start.sum()),
        "keys_in_multiple_blocks": int(repeated.sum()),
        "recordings_with_fewer_than_12_classes": int(
            (recordings["activity_classes"] < 12).sum()
        ),
        "blank_metadata": blank_metadata,
        "metadata_with_surrounding_whitespace": whitespace_metadata,
        "invalid_subject_or_session_ids": invalid_ids,
        "rows_with_invalid_sensor_values": int(
            invalid_sensor_rows.sum()
        ),
        "unexpected_columns": sorted(set(df.columns) - required),
    }

    args.out.mkdir(parents=True, exist_ok=True)

    (args.out / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    class_counts.to_csv(args.out / "class_counts.csv")
    sensor_stats.to_csv(
        args.out / "sensor_stats.csv", index=False
    )
    recordings.to_csv(args.out / "recordings.csv")
    coverage.to_csv(args.out / "class_coverage.csv")

    print("\nAUDIT SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\nCLASS DISTRIBUTION")
    print(
        class_counts.to_string(
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nSENSOR VALIDITY AND RANGE")
    print(sensor_stats.to_string(index=False))

    if repeated.any():
        print("\nRECORDING KEYS IN MULTIPLE BLOCKS (first 10)")
        print(recordings.loc[repeated].head(10).to_string())

    print(f"\nReports saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()