# Stage 01 — Whisper voice user interface

Baseline stage: a general-purpose ASR is used as the voice interface of the hygrometer.

## Pipeline

```
USB microphone (48 kHz, mono, int16)
    -> 1 s block
    -> float32 tensor, channel-first, normalized to [-1, 1]
    -> resample to 16 kHz
    -> WhisperProcessor + WhisperForConditionalGeneration (tiny.en)
    -> transcription -> punctuation stripped -> lowercase
    -> "up" enables sampling, "stop" disables it
```

The DHT11 is read only while collection is enabled, every 5 seconds, and each sample is
written to two Redis TimeSeries keys:

```
<mac_address>:temperature
<mac_address>:humidity
```

The device MAC address is derived from `uuid.getnode()` and can be overridden through
`DEVICE_MAC`.

## Measured baseline

| Model | Memory (MB) | Accuracy (%) | Latency per 1 s window (s) |
|---|---|---|---|
| tiny | 148.8 | 87.75 | 2.72 ± 0.62 |
| base | 282.3 | 91.00 | 6.35 ± 1.40 |
| small | 930.8 | 91.75 | 41.33 ± 1.69 |

`tiny.en` is the only viable candidate on a 2 GB Raspberry Pi 4. Even so, processing a
one-second window takes 2.72 s.

## Implementation notes

- **Inference runs inside the PortAudio callback.** This is the defect measured in this
  stage: the audio thread is blocked for the whole inference, PortAudio overruns and
  logs `input overflow`. Stage 04 moves inference to a worker thread.
- **Device index.** The original laboratory setup used `device=1`; the script now takes
  `--device` and falls back to the PortAudio default.
- **GPIO recovery.** A failed DHT transfer can leave the GPIO line claimed by the
  `libgpiod` helper. The reader restarts the helper process and re-initialises the
  sensor instead of failing permanently.
- **Whisper output filtering.** Whisper transcribes everything, not only commands, so
  the callback filters exact matches of `up` and `stop`. The report documented false
  positives on ordinary speech ("you", "oh").

The evaluation notebook for this stage was not part of the delivered code; the numbers
above come from the graded report in `docs/reports/hw1-report.pdf`.
