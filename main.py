import cv2
import json
import torch
import numpy as np
from collections import deque

from camera.webcam import get_frame, close_camera
from sensors.sensor_reader import get_sensor_data, close_serial
from models.attention_model import SensorAttentionModel, predict_fire
from models.mobilenet_model import predict_visual_fire
from fusion.late_fusion import fuse_predictions
from utils.config import WINDOW_SIZE, FIRE_THRESHOLD, DEVICE


# --- Build the sensor model and load its trained weights ---
sensor_model = SensorAttentionModel().to(DEVICE)
sensor_model.load_state_dict(torch.load("sensor_weights.pt", map_location=DEVICE))
sensor_model.eval()

# --- Load the normalization stats saved during training ---
# The model was trained on normalized readings, so we MUST apply the same
# mean/std here before inference, or the live predictions will be wrong.
with open("sensor_norm.json") as f:
    norm = json.load(f)
NORM_MEAN = np.array(norm["mean"], dtype=np.float32)
NORM_STD = np.array(norm["std"], dtype=np.float32)

sensor_window = deque(maxlen=WINDOW_SIZE)

# Persistence: require several consecutive fire frames before alarming,
# so one noisy spike can't trigger a false alarm.
fire_streak = 0
PERSISTENCE = 5

try:
    while True:
        frame = get_frame()
        if frame is None:
            break

        sensor_data = get_sensor_data()
        if sensor_data:
            sensor_window.append(list(sensor_data))

        if len(sensor_window) == WINDOW_SIZE:
            # Apply the SAME normalization used during training.
            sensor_array = (np.array(sensor_window, dtype=np.float32) - NORM_MEAN) / NORM_STD

            sensor_tensor = (
                torch.tensor(sensor_array, dtype=torch.float32)
                .unsqueeze(0)
                .to(DEVICE)
            )

            sensor_prob = predict_fire(sensor_model, sensor_tensor).item()
            visual_prob = predict_visual_fire(frame)
            final_score = fuse_predictions(visual_prob, sensor_prob)

            fire_streak = fire_streak + 1 if final_score > FIRE_THRESHOLD else 0
            label = "FIRE" if fire_streak >= PERSISTENCE else "SAFE"

            cv2.putText(
                frame,
                f"{label}: {final_score:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

        cv2.imshow("Fire Detection", frame)
        if cv2.waitKey(1) == 27:  # ESC to quit
            break

finally:
    close_camera()
    close_serial()
    cv2.destroyAllWindows()