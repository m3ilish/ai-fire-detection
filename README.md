# AI-Based Multimodal Fire Detection System for Embedded Deployment

A fully local fire detection system that combines a **camera** with **gas and temperature/humidity sensors** and runs entirely on an **NVIDIA Jetson Orin Nano** — no cloud required.

Graduation project at the German Jordanian University (GJU), built in a team of two · **Grade: 97/100**

## What it does

- Watches a scene with a camera and reads live data from an **MQ-2 gas sensor** and a **DHT22 temperature/humidity sensor**
- Fuses both inputs with two AI models running on the device
- Shows the result on a **web dashboard** with a 5-level risk scale: `SAFE → LOW → MEDIUM → HIGH → FIRE`

## Hardware

| Component | Role |
|---|---|
| NVIDIA Jetson Orin Nano (JetPack 6.2.1, Linux) | Runs the models, the pipeline and the dashboard |
| ESP32-C6 | Sensor node: reads the gas and temperature/humidity sensors |
| MQ-2 | Gas / smoke sensor |
| DHT22 | Temperature and humidity sensor |
| USB camera | Image input for the vision model |

## How it works

```mermaid
flowchart LR
    CAM[Camera] --> T1[Capture thread]
    S[MQ-2 + DHT22] --> ESP[ESP32-C6] --> T2[Sensor thread]
    T1 --> T3[Inference thread]
    T2 --> T3
    T3 --> V[Vision model<br/>MobileNetV3-Small]
    T3 --> A[Sensor model<br/>causal multi-head attention]
    V --> R[Risk level<br/>SAFE … FIRE]
    A --> R
    R --> D[Flask dashboard]
```

- **Vision branch:** MobileNetV3-Small, chosen because it is small enough to run in real time on the Jetson
- **Sensor branch:** causal multi-head attention model over the recent sensor time series
- **Pipeline:** three threads (capture, sensor, inference) so that slow inference never blocks data collection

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

Python · PyTorch 2.8 · TorchVision 0.23 · NumPy 1.26 · Flask · Linux (JetPack / L4T) · ESP32

## What I learned

- Always check that real sensor output matches your training data before you train
- Collect the failure cases (hard negatives) — they fix false alarms better than more of the same data
- On small datasets, a complex model has to earn its place against a simple baseline
