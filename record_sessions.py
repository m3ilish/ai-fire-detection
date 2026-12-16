"""
record_sessions.py — Record labeled sensor sessions for training.

Reads the ESP32 sensor stream and logs rows to a CSV in the format
train_sensor.py expects:  session,temperature,humidity,mq2,label

You record one SESSION at a time. For each session you pick a label:
  0 = non-fire (normal air, breathing, steam, warm object)
  1 = fire/smoke (lighter, match, candle, incense, cigarette smoke)

It prints the LIVE gas value as it records, so you can SEE the smoke
register while you capture it.

Run on the Jetson (or wherever the ESP32 is):
    python3 record_sessions.py

It appends to sensor_data_mine.csv so you can stop and start across
many sessions without losing earlier ones.
"""

import os
import csv
import time
import serial

from utils.config import SERIAL_PORT, BAUD_RATE

OUT = "sensor_data_mine.csv"
HEADER = ["session", "temperature", "humidity", "mq2", "label"]


def next_session_id(path):
    """Continue session numbering from whatever's already in the file."""
    if not os.path.exists(path):
        return 0
    last = -1
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                last = max(last, int(row["session"]))
            except (ValueError, KeyError):
                pass
    return last + 1


def main():
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)

    # Create file with header if new
    new_file = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(HEADER)
        f.flush()

    print("=" * 55)
    print(" SENSOR SESSION RECORDER")
    print("=" * 55)
    print("Each session = one scenario. Label 0 = non-fire, 1 = fire/smoke.")
    print("Tip: for a fire session, start in clean air, then introduce")
    print("smoke so the model sees the gas RISE over time.\n")

    session = next_session_id(OUT)

    while True:
        ans = input(f"\nStart session {session}? Enter label 0 or 1 "
                    f"(or 'q' to quit): ").strip().lower()
        if ans == "q":
            break
        if ans not in ("0", "1"):
            print("  Please type 0, 1, or q.")
            continue
        label = int(ans)

        dur = input("  How many seconds to record? (e.g. 60): ").strip()
        try:
            dur = float(dur)
        except ValueError:
            dur = 60.0

        print(f"\n  Recording session {session} (label={label}) for {dur:.0f}s...")
        print("  Watch the gas value — introduce smoke and see it climb.\n")

        # flush any stale serial buffer
        ser.reset_input_buffer()
        start = time.time()
        count = 0
        while time.time() - start < dur:
            line = ser.readline().decode(errors="ignore").strip()
            parts = line.split(",")
            if len(parts) != 3:
                continue
            try:
                temp = float(parts[0]); hum = float(parts[1]); gas = float(parts[2])
            except ValueError:
                continue
            writer.writerow([session, temp, hum, gas, label])
            f.flush()
            count += 1
            # live feedback every reading
            print(f"    t={temp:5.1f}C  h={hum:5.1f}%  gas={gas:7.1f}  "
                  f"[{count} rows]", end="\r")

        print(f"\n  Session {session} done — {count} rows saved.        ")
        session += 1

    f.close()
    ser.close()
    print(f"\nSaved to {OUT}. Sessions recorded: {session}")
    print("Next: convert + train on this file (see instructions).")


if __name__ == "__main__":
    main()