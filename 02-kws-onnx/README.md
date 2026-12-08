# Stage 02 — INT8 DS-CNN keyword spotter

Replacement of the Whisper VUI with a purpose-trained two-class keyword spotter that
respects three hard constraints.

## Pipeline

```
USB microphone (48 kHz, mono, int16)
    -> 1 s block, RMS energy gate
    -> float32, channel-first, normalized
    -> resample to 16 kHz
    -> MFCC frontend (ONNX, FP32)      -> (1, 10, 31)
    -> DS-CNN classifier (ONNX, INT8)  -> logits (1, 2)
    -> softmax -> top-1 probability
    -> state change only if p > 0.999
```

Classes: index 0 = `stop`, index 1 = `up`. The DHT11 and Redis TimeSeries behaviour is
unchanged from stage 01.

## Results

| Constraint | Required | Achieved |
|---|---|---|
| Test accuracy | > 99.4 % | **99.50 %** |
| Total ONNX size | < 300 KB | **207.8 KB** |
| Total median latency | < 5 ms | **2.7 ms** |

| Artifact | Size |
|---|---|
| `models/Group3_frontend.onnx` (FP32) | 155.6 KB |
| `models/Group3_model.onnx` (INT8 QDQ) | 52.3 KB |
| FP32 classifier before quantization | 158.1 KB |
| FP32 total | 313.6 KB |

Latency: 1.9 ms feature extraction + 0.9 ms classifier.

## Model

The classifier is a depthwise separable CNN:

- 3×3 convolution, 1 → 128 channels, stride 2, no bias, batch norm, ReLU
- depthwise 3×3 (groups = 128) + pointwise 1×1, twice
- global average pooling → linear 128 → 2

Depthwise separable convolution decouples spatial filtering from channel mixing and
reduces parameters by roughly 8× compared with dense 3×3 layers at the same width.
The 128 filters are applied per channel and then combined, which is what keeps the
parameter count low (about 1800 KB → 380 KB at export time).

## Feature extraction rationale

| Parameter | Value | Reason |
|---|---|---|
| Frame length | 32 ms = 512 samples | Power of two → FFT instead of a slower general STFT; keeps latency under 5 ms |
| Frame step | 32 ms (no overlap) | Reduces the number of frames given to the MFCC and therefore the FLOPS, which is the latency bottleneck. Some transition information between frames is lost, but the two keywords remain separable |
| Mel bins | 10 | Aggregates the spectrum and removes detail; reduces the first-layer parameter count quadratically (`channels × n_mels²`) |
| MFCCs | 10 | The DCT re-expresses the coefficients in another basis without discarding information; 10 is small and sufficient |
| `f_min` | 20 Hz | Raising it to remove low-frequency noise made accuracy worse |
| `f_max` | 8000 Hz | Required to capture the high-frequency sibilant `/s/` in "stop" |

## Training and optimization

| Parameter | Value |
|---|---|
| Training steps × batch | 2000 × 32 |
| Optimizer / learning rate | Adam / 1e-3 |
| Loss | Cross-entropy |
| Seed | 0 |
| Quantization | Static QDQ, MinMax calibration, QInt8 weights and activations, `per_channel=False` |

Post-training quantization was preferred over pruning because the Raspberry Pi has no
hardware acceleration for sparse matrices: pruning would reduce storage but not
inference latency, which is the actual constraint. PTQ reduces the classifier from
158.1 KB to 52.3 KB and uses INT8 vector instructions.

The calibration set is the validation split; the test split is only used for the final
measurement.

The training notebook exports the MFCC frontend in FP32 (quantizing the feature
extractor was considered too numerically sensitive) and quantizes only the classifier.

## Observed classifier behaviour

- The model is very sensitive to the onset of the words, especially the initial `UUU`
  in "up" and `SSS` in "stop". A prolonged "sss" can trigger the stop command.
- **"up" has a high false-positive rate.** Table microphones, scratching and common
  background sounds are consistently closer to "up" than to "stop" in the learned
  representation.
- The root cause is structural: the classifier is closed-set. Without an `unknown` or
  `silence` class, every input is forced into one of the two keywords.
- The RMS gate in `hygrometer.py` (threshold 500) discards low-energy blocks before the
  network and improves the behaviour slightly. It is active in the code; the graded
  report described it as inactive.
- A second limitation is temporal: a command pronounced across two consecutive
  one-second windows is split and not recognised.
- Noise injection and explicit silence/unknown augmentation were not applied; the
  training data is clean and noise-isolated, which explains the gap with real rooms.

## Reproducibility

`training/training.ipynb` contains the dataset pipeline, architecture, training loop,
ONNX export and static quantization. The dataset root is read from `MSC_ROOT` and
expects `<root>/train|validation|test/<keyword>_<n>.wav`. The dataset is not
redistributed.

`tools/benchmark_latency.py` reproduces the latency measurement on the target device.
