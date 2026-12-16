from utils.config import VISUAL_WEIGHT, SENSOR_WEIGHT


def fuse_predictions(visual_prob, sensor_prob):
    return VISUAL_WEIGHT * visual_prob + SENSOR_WEIGHT * sensor_prob