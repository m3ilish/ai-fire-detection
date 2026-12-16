# AI-Based Multimodal Fire Detection System for Embedded Deployment

A fully local fire detection system that combines a **camera** with **gas and temperature/humidity sensors** and runs entirely on an **NVIDIA Jetson Orin Nano** — no cloud required.

Graduation project at the German Jordanian University (GJU), built in a team of two · **Grade: 97/100**

## What it does

- Watches a scene with a camera and reads live data from an **MQ-2 gas sensor** and a **DHT22 temperature/humidity sensor**
- Runs two AI models on the device: one for the camera image, one for the recent sensor readings
- Combines both results and shows the live decision (`FIRE` / `SAFE`) and score on the camera image

## Hardware

| Component | Role |
|---|---|
| NVIDIA Jetson Orin Nano (JetPack 6.2.1, Linux) | Runs both models and the live detection loop |
| ESP32-C6 | Sensor node: reads the gas and temperature/humidity sensors |
| MQ-2 | Gas / smoke sensor |
| DHT22 | Temperature and humidity sensor |
| USB camera | Image input for the vision model |

## How it works

```mermaid
flowchart LR
    CAM[Camera] --> V[Vision model<br/>MobileNetV3-Small]
    S[MQ-2 + DHT22] --> ESP[ESP32-C6] -->|serial| W[Last 30 readings]
    W --> A[Sensor model<br/>causal multi-head attention]
    V --> F[Late fusion<br/>65% vision · 35% sensors]
    A --> F
    F --> P[Alarm only after<br/>5 high frames in a row]
    P --> O[FIRE / SAFE<br/>on the live image]
```

- **Vision branch:** MobileNetV3-Small, chosen because it is small enough to run in real time on the Jetson
- **Sensor branch:** causal multi-head attention model over the recent sensor time series
- **Fusion:** a weighted average of both probabilities, compared against a threshold of 0.7
- **False-alarm protection:** the alarm only fires after 5 consecutive high scores, so one noisy reading cannot trigger it

## Problems I solved

**1. Public data did not match real hardware.**
The sensor model was first trained on a public Kaggle dataset with MQ-2 values around **12,000**. Our real sensor reads in a range of **0–4,095**, so the model was useless on the real device. I recorded **13 labelled real-world sessions** on our own hardware and retrained the sensor branch.

**2. The camera thought my hand was fire.**
The vision model gave false alarms on skin-coloured objects such as a palm. I recorded **256 hard-negative webcam images** (things that look like fire but are not) and retrained it, which removed the false positives while keeping recall high.

**3. Honest evaluation.**
I wrote a comparison script that trains the attention model, an LSTM and a simple threshold rule on the same split. On our small sensor dataset, the threshold rule actually scored highest (F1 0.85 vs 0.76) — so the value of the attention model is in its interpretability (attention heatmaps show which moments drove a decision) and in generalising over time, not in a headline accuracy number.

## Results

**Vision branch (test set):** accuracy 0.972 · precision 0.983 · recall 0.987 · F1 0.985

**Sensor branch:** attention model vs LSTM vs threshold rule on the same test split

![Model comparison](docs/metrics_comparison.png)

**Attention heatmap:** which past timesteps the sensor model focused on for a fire window

<img src="docs/attention_heatmap.png" width="420" alt="Attention heatmap">

## Project structure

```
main.py                 # live loop: camera + sensors -> both models -> fused decision
camera/webcam.py        # camera capture
sensors/sensor_reader.py# reads temperature, humidity, MQ-2 from the ESP32 over serial
models/                 # MobileNetV3 vision model, attention model for sensor data
fusion/late_fusion.py   # weighted fusion of the two probabilities
training/               # dataset preparation, vision and sensor training
record_sessions.py      # record labelled real-world sensor sessions
add_negatives.py        # add hard-negative images to the dataset
compare_models.py       # attention vs LSTM vs threshold comparison
utils/config.py         # ports, window size, thresholds, fusion weights
```

## How to run

```bash
pip install -r requirements.txt

# 1. Train the vision model (expects dataset/train|val|test/fire|no_fire)
python -m training.train_visual --data dataset

# 2. Record your own sensor sessions, then train the sensor model
python record_sessions.py
python -m training.train_sensor --csv sensor_data_mine.csv

# 3. Run live detection (set SERIAL_PORT in utils/config.py first)
python main.py
```

## Tech stack

Python · PyTorch 2.8 · TorchVision 0.23 · NumPy 1.26 · OpenCV · pySerial · Linux (JetPack / L4T) · ESP32

## What I learned

- Always check that real sensor output matches your training data before you train
- Collect the failure cases (hard negatives) — they fix false alarms better than more of the same data
- On small datasets, a complex model has to earn its place against a simple baseline
