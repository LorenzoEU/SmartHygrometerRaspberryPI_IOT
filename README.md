# Smart Hygrometer — Edge AI & IoT on Raspberry Pi 4

A temperature and humidity monitoring node built in four stages, each one removing a
specific engineering constraint from the previous one:

**149 MB Whisper transformer → 208 KB INT8 keyword spotter → MQTT/REST IoT pipeline →
integrated KWS-gated publisher.**

Course project for *Efficient Computing for Artificial Intelligence* (ECAI),
Politecnico di Torino. Group 3: Samet Basaran, Murat Celik, Lorenzo Durante.

---

## 1. Project Overview

A Raspberry Pi 4 reads a DHT11 sensor and stores temperature and humidity samples in a
Redis TimeSeries database. The system starts as a voice-controlled appliance, is
rebuilt around a purpose-trained keyword spotter that meets three hard constraints
(accuracy, size, latency), and is finally refactored into a decoupled IoT pipeline with
MQTT ingestion and a REST read API. The last stage composes the two preceding
architectures into a single executable.

| | Stage 01 | Stage 02 | Stage 03 | Stage 04 |
|---|---|---|---|---|
| **Focus** | Feasibility of a general-purpose ASR as VUI | Constrained keyword spotting | Cloud transport and retrieval | Integration |
| **AI** | Whisper `tiny.en`, PyTorch FP32 | MFCC + DS-CNN, ONNX INT8 | — | Stage 02 KWS |
| **Transport** | Direct Redis writes | Direct Redis writes | MQTT publish/subscribe + REST | Stage 03 MQTT |
| **Activation** | Voice | Voice | Always on | Voice |
| **Status** | Measured baseline | Constraints met | Measured run | Reference implementation |

## 2. System Evolution

| | **01 — Whisper VUI** | **02 — INT8 Keyword Spotter** | **03 — MQTT / REST IoT** |
|---|---|---|---|
| **Objective** | Evaluate whether Whisper can drive a real-time voice interface on a 2 GB Pi | Meet accuracy, size and latency constraints with a purpose-built model | Decouple acquisition from storage and expose historical data |
| **Model** | `openai/whisper-tiny.en` | DS-CNN, 2 classes, static QDQ INT8 | — |
| **Footprint** | 148.8 MB (39 M parameters, FP32) | **207.8 KB** total ONNX | — |
| **VUI latency** | 2.72 ± 0.62 s per 1 s window | **2.7 ms** (1.9 ms frontend + 0.9 ms model) | — |
| **Accuracy** | 87.75 % (transcription, Mini Speech Commands) | 99.50 % (2-class closed-set) | — |
| **Transport** | `TS.ADD` from the Pi | `TS.ADD` from the Pi | MQTT → subscriber → Redis |
| **Read path** | None (Redis Cloud UI) | None | `GET /data/{mac}?count=N` |
| **Removed bottleneck** | — | ASR memory, CPU and 2.72 s latency | Edge↔database coupling, missing API |
| **Introduced constraint** | Inference inside the audio callback | Closed-set classifier, no `unknown` class | Public broker, no voice gate |

The two accuracy figures are **not comparable**: stage 01 measures Whisper transcription
accuracy, stage 02 measures closed-set two-way classification accuracy. They answer
different questions.

## 3. Architecture

### Stages 01–02 — edge acquisition with a voice gate

```mermaid
flowchart LR
    MIC["USB microphone<br/>48 kHz mono"] --> PI["Raspberry Pi 4"]
    DHT["DHT11<br/>GPIO4"] --> PI
    PI -->|"1 s audio blocks"| VUI["VUI<br/>Whisper 01 / DS-CNN 02"]
    VUI -->|"'up' / 'stop'"| PI
    PI -->|"RESP / TCP<br/>TS.ADD"| DB[("Redis TimeSeries")]
```

The Pi owns both the sensor and the cloud credentials. Every five seconds, when the
gate is open, it writes one temperature and one humidity sample tagged with the device
MAC address.

### Stage 03 — broker-decoupled telemetry

```mermaid
flowchart LR
    PI["Raspberry Pi 4<br/>+ DHT11"] -->|"MQTT 1883<br/>JSON envelope"| BROKER["MQTT broker"]
    BROKER -->|"subscribed topic"| SUB["Subscriber<br/>(notebook host)"]
    SUB -->|"RESP / TCP<br/>TS.ADD"| DB[("Redis TimeSeries")]
    CLIENT["Dashboard client"] -->|"GET /data/{mac}"| API["CherryPy REST API"]
    API -->|"TS.REVRANGE"| DB
```

The edge device holds no database credentials and does not know who consumes its data.
Storage is the subscriber's responsibility; retrieval is a read-only HTTP resource.

### Stage 04 — integrated system

```mermaid
flowchart LR
    MIC["USB microphone"] -->|"PortAudio callback<br/>copy only"| Q["Bounded queue"]
    Q --> WORKER["KWS worker thread<br/>ONNX INT8"]
    WORKER -->|"up / stop"| STATE["Publishing state"]
    DHT["DHT11"] --> MAIN["Main thread"]
    STATE --> MAIN
    MAIN -->|"MQTT JSON"| BROKER["MQTT broker"]
```

Moving inference off the audio callback is the structural fix that stage 01 needed:
the callback only copies a block, and a slow classifier drops audio instead of stalling
the audio thread.

## 4. Hardware & Wiring

| Component | Specification | Role |
|---|---|---|
| Compute | Raspberry Pi 4 Model B, 2 GB RAM reported | Edge acquisition, inference, publishing |
| Sensor | DHT11 | Temperature ±2 °C, humidity ±5 %RH, 1 Hz max |
| Microphone | USB Audio Class, mono, 48 kHz, 16-bit | Voice commands (stages 01, 02, 04) |
| OS | Raspberry Pi OS, libgpiod GPIO backend | Course-provided SD card |

```
        DHT11                              Raspberry Pi 4
     ┌─────────┐
     │  VCC    ├────────────────────────── 3V3   (pin 1)
     │  DATA   ├───────┬────────────────── GPIO4 (pin 7, board.D4)
     │  GND    ├───────┼────────────────── GND   (pin 6)
     └─────────┘       │
                       │
                     [10 kΩ]   external pull-up (bare sensor)
                       │
                      3V3
```

DHT11 breakout modules usually include the pull-up; the bare four-pin sensor does not.
The USB microphone connects to any USB 2.0 or 3.0 port.

### Protocols

| Link | Protocol | Port | Notes |
|---|---|---|---|
| DHT11 ↔ Pi | Proprietary single-wire, bit-banged timing via libgpiod | GPIO4 | 40-bit frame, not I2C/SPI/UART/1-Wire |
| Microphone → Pi | USB Audio Class, isochronous, s16le mono 48 kHz | USB | 48,000-frame blocks |
| Pi → Redis (01, 02) | RESP over TCP | configured | `TS.ADD` |
| Pi → broker (03, 04) | MQTT 3.1.1 over TCP | configured | JSON envelope, QoS configurable |
| Subscriber → Redis (03) | RESP over TCP | configured | `TS.ADD`, explicit retention |
| Client → API (03) | HTTP/1.1 | configured | CherryPy `MethodDispatcher` |
| API → Redis (03) | RESP over TCP | configured | `TS.REVRANGE` |

No I2C, SPI or UART bus is used anywhere in the project. The DHT11 uses a proprietary
single-wire timing protocol driven by toggling one GPIO; the microphone is a standard
USB audio device.

### MQTT payload

```json
{
  "mac_address": "0x###############",
  "timestamp": 1767882218545,
  "data": [
    {"name": "temperature", "value": 26},
    {"name": "humidity", "value": 28}
  ]
}
```

### REST resource

```
GET /data/{mac_address}?count=N
```

| Status | Condition |
|---|---|
| 200 | Both series exist; body contains chronological `timestamp`, `temperature`, `humidity` arrays |
| 400 | Missing MAC, missing `count`, `count <= 0` or `count > 1000` |
| 404 | MAC address not present in the database |

## 5. Repository Structure

```
.
├── 01-whisper-vui/              # Stage 01: Whisper-tiny VUI, direct Redis writes
│   ├── hygrometer.py
│   ├── msc_dataset.py           # exploratory dataset class, not used at runtime
│   └── requirements.txt
├── 02-kws-onnx/                 # Stage 02: DS-CNN keyword spotter
│   ├── hygrometer.py
│   ├── models/
│   │   ├── Group3_frontend.onnx # MFCC frontend, FP32, 155.6 KB
│   │   └── Group3_model.onnx    # DS-CNN, INT8, 52.3 KB
│   ├── training/
│   │   ├── training.ipynb       # dataset pipeline, training, ONNX export, PTQ
│   │   └── requirements.txt
│   ├── tools/
│   │   └── benchmark_latency.py # median latency harness
│   └── requirements.txt
├── 03-mqtt-rest-iot/            # Stage 03: MQTT publisher, subscriber, REST API
│   ├── rpi/publisher.py
│   ├── cloud/
│   │   ├── subscriber.ipynb
│   │   ├── rest_server.ipynb
│   │   └── rest_client.ipynb
│   └── requirements.txt
├── 04-integrated-system/        # Stage 04: KWS-gated MQTT publisher
│   ├── publisher_kws.py
│   └── requirements.txt
├── docs/
│   ├── benchmarks.md            # extended tables and experiment notes
│   └── reports/                 # the three graded one-page reports
│       ├── hw1-report.pdf
│       ├── hw2-report.pdf
│       └── hw3-report.pdf
├── .env.example                 # configuration template, placeholder values only
├── .gitignore
├── .gitattributes
├── LICENSE
└── README.md
```

Credentials, device identifiers and deployment URLs are read from environment variables.
`.env.example` documents the required keys with placeholder values; no secret is stored
in the repository. The MQTT broker, topic and device MAC are not hardcoded in the source.

## 6. Experimental Results & Benchmarks

### 6.1 Stage 01 — Whisper evaluation

Memory is derived from parameter count at FP32 (4 bytes per parameter). Latency is per
one-second audio window.

| Model | Params (M) | FP32 memory (MB) | Accuracy (%) | Latency (s) |
|---|---|---|---|---|
| tiny | 39 | 148.8 | 87.75 | 2.72 ± 0.62 |
| base | 74 | 282.3 | 91.00 | 6.35 ± 1.40 |
| small | 244 | 930.8 | 91.75 | 41.33 ± 1.69 |
| medium | 769 | 2933.5 | 91.88 | not run |
| large | 1550 | 5912.8 | not run | not run |
| large-v2 | 1550 | 5912.8 | not run | not run |

Medium and large do not fit the 2 GB RAM budget. A one-second command window costs
2.72 s on tiny: the pipeline is slower than real time, the audio callback overruns and
PortAudio reports `input overflow`. This measurement is the reason stage 02 exists.

### 6.2 Stage 02 — Constraint compliance

| Constraint | Required | Achieved | Margin |
|---|---|---|---|
| Test accuracy | > 99.4 % | **99.50 %** | +0.10 pp |
| Total ONNX size | < 300 KB | **207.8 KB** | −92.2 KB |
| Total median latency | < 5 ms | **2.7 ms** | −2.3 ms |

| Artifact | Format | Size |
|---|---|---|
| MFCC frontend | ONNX FP32 | 155.6 KB |
| DS-CNN (after PTQ) | ONNX INT8 QDQ | 52.3 KB |
| Total | | 207.8 KB |

Latency split: feature extraction 1.9 ms, classifier 0.9 ms.

### 6.3 Stage 02 — Feature extraction and training

| Feature parameter | Value | Technical reason |
|---|---|---|
| Sampling rate | 16 kHz | Nyquist limit at 8 kHz |
| Frame length / step | 32 ms / 32 ms (512 / 512 samples) | Power-of-two FFT, zero overlap: 31 frames per window instead of ~98 |
| `n_fft` | 512 | Fastest FFT path |
| Mel bins / MFCCs | 10 / 10 | Quadratic reduction of the first convolution's parameters |
| `f_min` / `f_max` | 20 Hz / 8000 Hz | Preserves the high-frequency sibilant `/s/` in "stop" |

| Training parameter | Value |
|---|---|
| Steps × batch | 2000 × 32 (64,000 sampled windows) |
| Optimizer / learning rate | Adam / 1e-3 |
| Loss | Cross-entropy |
| Seed | 0 |
| Quantization | Static QDQ, MinMax calibration, QInt8 weights and activations, per-channel off |

The classifier is a depthwise separable CNN: a 3×3 convolution expanding the MFCC input
to 128 channels, two depthwise (3×3) + pointwise (1×1) blocks, global average pooling and
a linear layer to two classes. Depthwise separable convolution reduces parameters by
roughly 8× compared with dense 3×3 layers at the same width.

### 6.4 Stage 03 — End-to-end MQTT run

Captured from the subscriber notebook over one continuous session:

| Metric | Value |
|---|---|
| Messages received | 52 |
| Observation window | 336.3 s |
| Mean inter-arrival | 6.59 s (nominal 5 s) |
| Modal inter-arrival | 5.255 s |
| Intervals > 6 s | 11 of 51 (8 × ~10.5 s, 3 × ~15.8 s) |
| Samples vs. ideal 5 s period | 52 vs ~68 (≈76 %) |
| Temperature range | 23.5 – 31.4 °C |
| Humidity range | 24 – 86 %RH |

The 5.255 s mode is the nominal sleep plus sensor read and publish time. Missed cycles
correspond to DHT read errors skipped by the publisher. No MQTT or REST latency
measurement was performed.

### 6.5 Measurement status

| Artifact | Evidence |
|---|---|
| Stage 01 accuracy, memory, latency | Graded report (`docs/reports/hw1-report.pdf`) |
| Stage 02 constraints | Graded report, ONNX artifacts and `tools/benchmark_latency.py` |
| Stage 03 throughput and ranges | Subscriber notebook session |
| Stage 04 | Reference implementation, not independently benchmarked |

## 7. Reports and Provenance

The three graded one-page reports are kept in `docs/reports/` as the primary evidence
for the numbers above. Extended tables and experiment notes are in `docs/benchmarks.md`.
Course assignment documents are not redistributed.

## 8. License

Code released under the MIT License (see `LICENSE`).
Reports and documentation © 2026 the authors, all rights reserved.
