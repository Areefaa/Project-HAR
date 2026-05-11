"""
merge_data.py
─────────────────────────────────────────────────────────────────────────────
Reads all CSV sensor files from the `data/` folder, synchronises them by
their timestamps (via interpolation onto a common time grid), merges each
(activity, session) pair into one row-per-timestep DataFrame, appends a
`label` column for the activity class, and saves the final master CSV.

File-naming convention expected:
    {SensorType}_{Activity}_{SessionID}.csv
    e.g.  Linear Acceleration_Jalan_001.csv
          Gyroscope_Lari_002.csv

Output
------
    master_dataset.csv   – merged, labelled, ready-to-use dataset
    master_dataset.pkl   – same data as a Pickle (faster re-load)
"""

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR   = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent
OUTPUT_CSV = OUTPUT_DIR / "master_dataset.csv"
OUTPUT_PKL = OUTPUT_DIR / "master_dataset.pkl"

# Map file-name fragments → clean label names
ACTIVITY_LABEL_MAP = {
    "duduk"  : "Duduk",
    "jalan"  : "Jalan",
    "lari"   : "Lari",
    "tangga" : "Naik Tangga",
    "push up": "Push Up",
    "pushup" : "Push Up",
}

# Which sensor-type prefixes to expect
SENSOR_LINACCEL = "linear"   # matches "linear acceleration" / "linear_acceleration"
SENSOR_GYRO     = "gyroscope"


# ── Helper functions ──────────────────────────────────────────────────────────

def parse_filename(filepath: Path):
    """
    Extract (sensor_type, activity, session_id) from a CSV filename.
    Returns None if the file does not match the expected pattern.
    """
    stem = filepath.stem.lower().replace("_", " ")

    # Identify sensor type
    if stem.startswith("linear"):
        sensor = "linacc"
    elif stem.startswith("gyroscope"):
        sensor = "gyro"
    else:
        return None  # unknown sensor – skip

    # Session ID is the trailing numeric token (e.g. "001", "002")
    session_match = re.search(r"(\d{3})$", stem.strip())
    if not session_match:
        return None
    session = session_match.group(1)

    # Activity is everything between sensor prefix and session id
    # Remove leading sensor keyword(s) and trailing session digits
    stem_clean = re.sub(r"^(linear acceleration|linear accel|gyroscope)\s*", "", stem)
    stem_clean = re.sub(r"\s*\d{3}$", "", stem_clean).strip()

    # Match to a canonical label
    label = None
    for key, val in ACTIVITY_LABEL_MAP.items():
        if key in stem_clean:
            label = val
            break
    if label is None:
        print(f"  [WARN] Could not determine activity from '{filepath.name}' — skipped.")
        return None

    return sensor, label, session


def load_sensor_csv(filepath: Path):
    """Load a sensor CSV and return a tidy DataFrame with a 'time' column."""
    df = pd.read_csv(filepath)
    # Rename the first column to a uniform 'time' key
    df.rename(columns={df.columns[0]: "time"}, inplace=True)
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df.dropna(subset=["time"], inplace=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def rename_sensor_columns(df: pd.DataFrame, sensor_prefix: str) -> pd.DataFrame:
    """
    Prefix every non-time column with sensor_prefix so columns from different
    sensors don't collide in the merged frame.
    """
    rename_map = {}
    for col in df.columns:
        if col == "time":
            continue
        # Strip parenthetical units and whitespace, then apply prefix
        short = re.sub(r"\s*\(.*?\)", "", col).strip().lower()
        short = re.sub(r"\s+", "_", short)
        rename_map[col] = f"{sensor_prefix}_{short}"
    return df.rename(columns=rename_map)


def sync_and_merge(df_a: pd.DataFrame, df_b: pd.DataFrame) -> pd.DataFrame:
    """
    Merge two sensor DataFrames onto a shared time grid.

    Strategy:
    1. Build a unified time axis that covers both sensors (union of all
       timestamps, clipped to the overlapping range).
    2. Interpolate each sensor's columns onto that grid.
    3. Return the joined DataFrame.
    """
    t_start = max(df_a["time"].iloc[0],  df_b["time"].iloc[0])
    t_end   = min(df_a["time"].iloc[-1], df_b["time"].iloc[-1])

    if t_start >= t_end:
        print("  [WARN] No overlapping time range between sensors — returning empty.")
        return pd.DataFrame()

    # Union of timestamps within the overlapping window
    times_a = df_a.loc[(df_a["time"] >= t_start) & (df_a["time"] <= t_end), "time"]
    times_b = df_b.loc[(df_b["time"] >= t_start) & (df_b["time"] <= t_end), "time"]
    common_time = np.union1d(times_a.values, times_b.values)

    def interp_df(df: pd.DataFrame, new_times: np.ndarray) -> pd.DataFrame:
        result = {"time": new_times}
        for col in df.columns:
            if col == "time":
                continue
            result[col] = np.interp(new_times, df["time"].values, df[col].values)
        return pd.DataFrame(result)

    merged_a = interp_df(df_a, common_time)
    merged_b = interp_df(df_b, common_time)

    # Join on time (exact match after interpolation)
    merged = pd.merge(merged_a, merged_b, on="time", how="inner")
    return merged


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  HAR Data Merger — Timestamp Sync & Label Assignment")
    print("=" * 65)

    # 1. Discover and catalogue all CSVs
    files = sorted(DATA_DIR.glob("*.csv"))
    print(f"\n[1] Found {len(files)} CSV files in '{DATA_DIR}'")

    catalogue: dict[tuple, dict] = {}   # key = (label, session)

    for f in files:
        info = parse_filename(f)
        if info is None:
            continue
        sensor, label, session = info
        key = (label, session)
        if key not in catalogue:
            catalogue[key] = {}
        if sensor in catalogue[key]:
            print(f"  [WARN] Duplicate sensor '{sensor}' for {key} — keeping first: "
                  f"{catalogue[key][sensor].name}")
        else:
            catalogue[key][sensor] = f

    print(f"\n[2] Identified {len(catalogue)} (activity, session) pairs:")
    for (lbl, ses), sensors in sorted(catalogue.items()):
        sensor_names = ", ".join(sensors.keys())
        print(f"    {lbl:<15}  session={ses}  sensors=[{sensor_names}]")

    # 2. Process each pair
    all_frames = []

    print("\n[3] Processing pairs ...")
    for (label, session), sensors in sorted(catalogue.items()):
        tag = f"{label} / session {session}"
        print(f"\n  >> {tag}")

        has_gyro    = "gyro"   in sensors
        has_linacc  = "linacc" in sensors

        if not has_gyro and not has_linacc:
            print("    [SKIP] No usable sensor files.")
            continue

        if has_gyro:
            df_gyro = load_sensor_csv(sensors["gyro"])
            df_gyro = rename_sensor_columns(df_gyro, "gyro")
            print(f"    Gyroscope     : {len(df_gyro):>6} rows  "
                  f"[{df_gyro['time'].iloc[0]:.3f}s – {df_gyro['time'].iloc[-1]:.3f}s]")

        if has_linacc:
            df_linacc = load_sensor_csv(sensors["linacc"])
            df_linacc = rename_sensor_columns(df_linacc, "linacc")
            print(f"    Lin. Accel.   : {len(df_linacc):>6} rows  "
                  f"[{df_linacc['time'].iloc[0]:.3f}s – {df_linacc['time'].iloc[-1]:.3f}s]")

        # Merge based on what's available
        if has_gyro and has_linacc:
            merged = sync_and_merge(df_gyro, df_linacc)
        elif has_gyro:
            merged = df_gyro.copy()
        else:
            merged = df_linacc.copy()

        if merged.empty:
            print("    [SKIP] Merged frame is empty.")
            continue

        merged["label"]   = label
        merged["session"] = session
        all_frames.append(merged)
        print(f"    Merged frame  : {len(merged):>6} rows  "
              f"[{merged['time'].iloc[0]:.3f}s – {merged['time'].iloc[-1]:.3f}s]")

    # 3. Concatenate everything
    if not all_frames:
        print("\n[ERROR] No data was processed. Check file naming.")
        return

    print("\n[4] Concatenating all frames …")
    master = pd.concat(all_frames, ignore_index=True)

    # Reorder columns: time | sensor data | label | session
    non_meta = [c for c in master.columns if c not in ("time", "label", "session")]
    master = master[["time"] + non_meta + ["label", "session"]]

    # 4. Summary
    print("\n" + "=" * 65)
    print("  Master Dataset Summary")
    print("=" * 65)
    print(f"  Total rows    : {len(master):,}")
    print(f"  Total columns : {len(master.columns)}")
    print(f"\n  Columns:\n    " + "\n    ".join(master.columns.tolist()))
    print(f"\n  Label distribution:")
    for lbl, cnt in master["label"].value_counts().items():
        print(f"    {lbl:<15}: {cnt:>7,} rows")

    # 5. Save
    master.to_csv(OUTPUT_CSV, index=False)
    master.to_pickle(OUTPUT_PKL)
    print(f"\n[5] Saved:\n    {OUTPUT_CSV}\n    {OUTPUT_PKL}")
    print("\n  Done!")


if __name__ == "__main__":
    main()
