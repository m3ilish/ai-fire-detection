"""
convert_smoke_csv.py
--------------------
Converts the Kaggle "Smoke Detection Dataset" into the format train_sensor.py
expects:  session,temperature,humidity,mq2,label

By default it slices the recording into fixed-length chunks (--chunk rows each)
so that a dataset recorded as a few long runs still yields many sessions,
which the 70/15/15 split needs. Use --by-time to instead split on UTC gaps.
"""

import argparse
import pandas as pd
import numpy as np


def pick(colnames, *candidates):
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in colnames}
    for cand in candidates:
        key = cand.lower().replace(" ", "").replace("_", "")
        if key in norm:
            return norm[key]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="sensor_data.csv")
    ap.add_argument("--chunk", type=int, default=60,
                    help="Rows per session when chunking (default 60).")
    ap.add_argument("--by-time", action="store_true",
                    help="Split by UTC gaps instead of fixed chunks.")
    ap.add_argument("--gap-seconds", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    cols = list(df.columns)

    temp_c = pick(cols, "Temperature[C]", "Temperature", "TemperatureC")
    hum_c  = pick(cols, "Humidity[%]", "Humidity")
    gas_c  = pick(cols, "Raw H2", "RawH2", "TVOC[ppb]", "eCO2[ppm]")
    lbl_c  = pick(cols, "Fire Alarm", "FireAlarm", "label", "Label")
    utc_c  = pick(cols, "UTC", "Time", "Timestamp")

    missing = [n for n, c in [("temperature", temp_c), ("humidity", hum_c),
                              ("gas/mq2", gas_c), ("label", lbl_c)] if c is None]
    if missing:
        raise SystemExit(f"Could not find these columns: {missing}\nColumns present: {cols}")

    print("Column mapping:")
    print(f"  temperature <- {temp_c}")
    print(f"  humidity    <- {hum_c}")
    print(f"  mq2         <- {gas_c}")
    print(f"  label       <- {lbl_c}")

    out = pd.DataFrame({
        "temperature": pd.to_numeric(df[temp_c], errors="coerce"),
        "humidity":    pd.to_numeric(df[hum_c], errors="coerce"),
        "mq2":         pd.to_numeric(df[gas_c], errors="coerce"),
        "label":       pd.to_numeric(df[lbl_c], errors="coerce"),
    })

    if args.by_time and utc_c is not None:
        utc = pd.to_numeric(df[utc_c], errors="coerce")
        diff = utc.diff()
        boundary = (diff > args.gap_seconds) | (diff < 0)
        session = boundary.cumsum().astype(int)
        session_source = f"UTC gaps > {args.gap_seconds}s"
    else:
        # Fixed-length chunks: session = row_index // chunk
        session = pd.Series(np.arange(len(df)) // args.chunk, dtype=int)
        session_source = f"fixed chunks of {args.chunk} rows"

    out.insert(0, "session", session.values)

    before = len(out)
    out = out.dropna().reset_index(drop=True)
    out["label"] = out["label"].round().astype(int)
    dropped = before - len(out)

    out.to_csv(args.out, index=False)

    n_sessions = out["session"].nunique()
    n_fire = int((out["label"] == 1).sum())
    n_nofire = int((out["label"] == 0).sum())
    print(f"\nSessions derived from: {session_source}")
    print(f"Rows written: {len(out)}  (dropped {dropped} bad rows)")
    print(f"Sessions: {n_sessions}")
    print(f"Labels: {n_fire} fire, {n_nofire} no-fire")
    if n_fire and n_nofire:
        print(f"Expected pos_weight ~= {n_nofire / n_fire:.2f}")
    if n_sessions < 10:
        print("\nNOTE: still few sessions — lower --chunk (e.g. --chunk 30) for more.")
    print(f"\nSaved -> {args.out}")
    print(f"Now run:  python -m training.train_sensor --csv {args.out}")


if __name__ == "__main__":
    main()