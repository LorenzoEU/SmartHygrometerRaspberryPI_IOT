# Benchmarks and experiment notes

Extended data behind the summary tables in the top-level `README.md`. Every number comes
from one of the three graded reports (`docs/reports/`) or from the recorded notebook
sessions of stage 03. No value is estimated.

---

## 1. Whisper evaluation (stage 01)

Memory is computed from the parameter count at FP32:

```
memory_MB = parameters × 4 bytes / 1024²
```

| Model | Parameters (M) | FP32 memory (MB) | Accuracy (%) | Latency, 1 s window (s) |
|---|---|---|---|---|
| tiny | 39 | 148.8 | 87.75 | 2.72 ± 0.62 |
| base | 74 | 282.3 | 91.00 | 6.35 ± 1.40 |
| small | 244 | 930.8 | 91.75 | 41.33 ± 1.69 |
| medium | 769 | 2933.5 | 91.88 | not run |
| large | 1550 | 5912.8 | not run | not run |
| large-v2 | 1550 | 5912.8 | not run | not run |

Notes:

- Accuracy gain from tiny to small is 4.0 pp (87.75 → 91.75) for 6.3× the memory and
  15.2× the latency.
- Medium and large were not evaluated: the Deepnote runtime and the 2 GB Raspberry Pi
  cannot hold them.
- The original report described memory growth as exponential. It is not: parameter
  counts grow by multiplicative steps (1.9×, 3.3×, 3.2×, 2.0×), so memory scales with
  parameter count.
- The report does not record on which device the latency was measured.

## 2. Keyword spotter (stage 02)

### 2.1 Feature extraction

| Hyperparameter | Value |
|---|---|
| Sampling rate | 16000 Hz |
| Frame length | 0.032 s = 512 samples |
| Frame step | 0.032 s = 512 samples |
| `n_fft` | 512 |
| `center` | False |
| `n_mels` | 10 |
| `n_mfcc` | 10 |
| `f_min` | 20 Hz |
| `f_max` | 8000 Hz |
| `log_mels` | True |
| Frames per 1 s window | 31 |

The frame length is exactly 512 samples at 16 kHz, a power of two, which lets the STFT
use an FFT instead of a general transform. A zero frame step (no overlap) gives 31
frames per window instead of roughly 98 with 50 % overlap, reducing the FLOPS that
dominate latency. Ten Mel bins and ten MFCCs reduce the first convolution's parameter
count quadratically while keeping enough spectral resolution to separate the two
keywords.

### 2.2 Training

| Hyperparameter | Value |
|---|---|
| Training steps | 2000 |
| Batch size | 32 |
| Sampled windows | 64,000 (replacement sampling) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Cross-entropy |
| Random seed | 0 |
| Quantization calibration | validation split |

Increasing the training budget beyond 2000 steps did not produce a meaningful accuracy
gain in the reported experiments.

### 2.3 Model

| Property | Value |
|---|---|
| Input | `(1, 10, 31)` |
| Initial convolution | 3×3, 1 → 128, stride 2, no bias |
| Depthwise blocks | 2 × [3×3 depthwise (groups=128) + 1×1 pointwise] |
| Normalization | BatchNorm after every convolution |
| Activation | ReLU |
| Pooling | Global average |
| Classifier | Linear 128 → 2 |
| Parameters reduction | ≈ 8× versus dense 3×3 layers at equal width |

### 2.4 Quantization

| Property | Value |
|---|---|
| Method | Static post-training quantization, QDQ |
| Calibration | MinMax |
| Weight type | QInt8 |
| Activation type | QInt8 |
| Per-channel | False |
| Frontend | FP32 (not quantized) |

Rationale recorded during the work:

- Quantizing the feature extractor was considered too numerically sensitive; only the
  classifier was quantized.
- Pruning was rejected because the Raspberry Pi has no sparse-matrix acceleration: it
  would reduce file size but not inference latency.
- PTQ reduces the classifier from 158.1 KB to 52.3 KB.

### 2.5 Final measurements

| Metric | Value |
|---|---|
| Accuracy | 99.50 % |
| Frontend size | 155.6 KB |
| Classifier size (INT8) | 52.3 KB |
| Total size | 207.8 KB |
| Feature extraction latency | 1.9 ms |
| Classifier latency | 0.9 ms |
| Total latency | 2.7 ms |

| Constraint | Threshold | Result |
|---|---|---|
| Accuracy | > 99.4 % | 99.50 % |
| Size | < 300 KB | 207.8 KB |
| Median latency | < 5 ms | 2.7 ms |

### 2.6 Classifier behaviour

- Strong sensitivity to word onsets: the initial `UUU` of "up" and `SSS` of "stop" carry
  most of the decision. A sustained "sss" can trigger `stop`.
- `up` accumulates false positives on table microphones, scratching and ordinary
  background sounds.
- The classifier is closed-set: no `unknown` or `silence` class, so every input is
  forced into `stop` or `up`. A three-class design (`stop`, `up`, `unknown`) plus a
  silence detector was identified as the correct extension but was not implemented.
- The RMS energy gate (threshold 500) is active in `hygrometer.py`; the report states it
  was inactive. The code is authoritative.
- No noise injection or noise augmentation was used in training; the dataset is clean
  and noise-isolated.
- Commands split across two consecutive one-second windows are not recognised.

## 3. MQTT session (stage 03)

Recorded subscriber session, 52 messages. Inter-arrival values in seconds:

```
10.512, 10.512, 5.255, 5.254, 5.255, 5.255, 5.255, 5.254, 5.255, 5.255,
5.255, 10.511, 10.512, 15.768, 5.255, 5.255, 5.254, 10.512, 5.255, 5.254,
5.255, 5.255, 5.255, 5.254, 15.769, 5.254, 5.255, 5.255, 5.255, 5.254,
5.255, 10.511, 5.255, 5.257, 10.514, 5.255, 5.255, 5.255, 5.255, 5.254,
5.255, 10.512, 5.254, 5.255, 5.255, 5.254, 5.256, 5.255, 10.511, 5.255,
5.255
```

| Metric | Value |
|---|---|
| Messages | 52 |
| Window | 336.337 s |
| Mean interval | 6.595 s |
| Minimum interval | 5.254 s |
| Maximum interval | 15.769 s |
| Intervals > 6 s | 11 of 51 |
| Expected samples at strict 5 s | ≈ 68 |
| Delivery ratio | 52 / 68 ≈ 76 % |
| Temperature | 23.5 – 31.4 °C |
| Humidity | 24 – 86 %RH |

Interpretation:

- The 5.255 s mode is `time.sleep(5)` plus the blocking DHT read and publish.
- The 10.5 s and 15.8 s gaps are missed cycles: the publisher caught a DHT read error
  and skipped the sample while keeping the sleep.
- The current `publisher.py` schedules on `time.monotonic()` and does not accumulate
  read time.

## 4. Methodology and provenance

| Stage | What was measured | Where |
|---|---|---|
| 01 | Whisper accuracy/memory/latency table | `docs/reports/hw1-report.pdf` |
| 02 | Accuracy, ONNX size, median latency | `docs/reports/hw2-report.pdf`, ONNX artifacts, `tools/benchmark_latency.py` |
| 03 | Message count, timing, sensor ranges | Recorded subscriber notebook session |
| 03 | REST status codes | Recorded server and client notebook sessions |
| 04 | Not measured | — |

Resource consumption (CPU load, RAM, power) was not profiled in any stage and is not
claimed anywhere in this repository.
