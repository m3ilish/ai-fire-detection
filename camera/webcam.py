import cv2
from utils.config import CAMERA_INDEX


camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    raise RuntimeError(f"Could not open camera at index {CAMERA_INDEX}.")


def get_frame():
    success, frame = camera.read()
    return frame if success else None


def close_camera():
    camera.release()