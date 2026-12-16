import serial
from utils.config import SERIAL_PORT, BAUD_RATE


# timeout=1 stops readline() from blocking the whole loop forever.
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)


def get_sensor_data():
    try:
        line = ser.readline().decode(errors="ignore").strip()
        values = line.split(",")

        if len(values) != 3:
            return None

        temperature = float(values[0])
        humidity = float(values[1])
        mq2 = float(values[2])

        return temperature, humidity, mq2

    except (ValueError, serial.SerialException) as e:
        # Specific, not silent — you can see WHY a read failed.
        print(f"[sensor] read failed: {e}")
        return None


def close_serial():
    ser.close()