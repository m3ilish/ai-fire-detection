import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V3_Small_Weights

from utils.config import DEVICE


# Load pretrained MobileNetV3 Small and replace the 1000-class ImageNet head
# with a single "fire" output.
weights = MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)

# Load the fine-tuned weights produced by training/train_visual.py.
VISUAL_WEIGHTS = "visual_weights.pt"
if os.path.exists(VISUAL_WEIGHTS):
    model.load_state_dict(torch.load(VISUAL_WEIGHTS, map_location=DEVICE))
else:
    print(f"[vision] {VISUAL_WEIGHTS} not found - the fire head is untrained.")
model = model.to(DEVICE).eval()

_preprocess = weights.transforms()  # correct resize/normalize for this model


@torch.no_grad()
def predict_visual_fire(frame):
    # OpenCV gives BGR; convert to RGB, then to a normalized tensor.
    rgb = frame[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1)
    x = _preprocess(x).unsqueeze(0).to(DEVICE)
    return torch.sigmoid(model(x)).item()