# Stage 04 — Integrated system

Composition of stage 02 (KWS) and stage 03 (MQTT transport) into one executable running
on the Raspberry Pi.

## Behaviour

- The DHT11 is sampled every five seconds **only while publishing is enabled**.
- The USB microphone is always listening; the KWS worker toggles the publishing state.
- `up` (p > threshold) enables publishing, `stop` disables it.
- Each enabled sample is published as the stage 03 JSON envelope with QoS and topic from
  the environment.

## Thread model

```
PortAudio callback (real time)
    |  copy only, non-blocking
    v
bounded queue (maxsize 2)
    |  drop on overflow
    v
KWS worker thread
    |  RMS gate -> resample -> MFCC frontend -> INT8 classifier -> softmax
    v
threading.Event (publishing state)
    ^
    |  read
main thread -----> DHT11 read -----> MQTT publish
```

Stage 02 ran inference inside the callback: a one-second block blocked the audio thread
for the whole classifier latency and produced input overflows in stage 01. Here the
callback only copies the block, and a slow classifier drops audio rather than stalling
the stream.

## State machine

| Current state | Input | Condition | Next state |
|---|---|---|---|
| disabled | `up` | top-1 probability > `KWS_CONFIDENCE` | enabled |
| enabled | `stop` | top-1 probability > `KWS_CONFIDENCE` | disabled |
| any | any | top-1 probability ≤ threshold | unchanged |
| any | silence | RMS < 500 | unchanged |

On a transition to enabled, the first sample is published immediately; subsequent
samples follow the monotonic schedule.

## Artifacts reuse

The classifier and frontend are the ONNX files evaluated in stage 02:

```
../02-kws-onnx/models/Group3_frontend.onnx
../02-kws-onnx/models/Group3_model.onnx
```

The path can be overridden with `KWS_MODEL_DIR`. The preprocessing chain, class order
and confidence threshold are identical to stage 02.

## Status

Reference implementation. The ONNX pipeline and the MQTT publisher are measured
separately in stages 02 and 03; this composition has not been benchmarked end to end.
