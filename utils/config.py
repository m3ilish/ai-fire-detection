import torch

# ==========================
# SERIAL SETTINGS
# ==========================
# Jetson/Linux uses /dev/tty*, NOT Windows COMx.
# Check the real one with:  ls /dev/ttyUSB* /dev/ttyACM*
SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200

# ==========================
# CAMERA SETTINGS
# ==========================
CAMERA_INDEX = 0

# ==========================
# MODEL SETTINGS
# ==========================
WINDOW_SIZE = 30
EMBED_DIM = 64
NUM_HEADS = 4
NUM_FEATURES = 3

# ==========================
# FIRE DECISION
# ==========================
FIRE_THRESHOLD = 0.7
VISUAL_WEIGHT = 0.65
SENSOR_WEIGHT = 0.35

# ==========================
# DEVICE
# ==========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"