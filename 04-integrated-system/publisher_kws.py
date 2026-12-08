"""Smart Hygrometer - integrated system (stages 02 + 03).

The DS-CNN keyword spotter gates an MQTT publisher:

    USB mic -> 1 s blocks -> worker thread -> KWS (ONNX INT8)
    DHT11   -> GPIO4       -> main thread  -> MQTT JSON payload

Unlike stage 02, inference does not run in the PortAudio callback. The callback
only copies the block into a bounded queue, so a slow inference cannot stall the
audio thread.

Voice commands: "up" enables publishing, "stop" disables it. State changes only
when the top-1 probability is above the configured threshold.

This stage composes the artifacts of stages 02 and 03. It is a reference
implementation: the ONNX models are the ones evaluated in stage 02.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import adafruit_dht
import board
import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt
import sounddevice as sd
import torch
import torchaudio
from scipy.special import softmax

LOGGER_NAME = "IntegratedHygrometer"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = BASE_DIR.parent / "02-kws-onnx" / "models"
LOG_DIR = BASE_DIR / "logs"

CLASSES = ["stop", "up"]
SAMPLE_RATE = 48000
TARGET_RATE = 16000
BLOCKSIZE = SAMPLE_RATE  # one-second windows
RMS_GATE = 500.0


@dataclass(frozen=True)
class Config:
    """Runtime configuration resolved from flags and environment variables."""

    broker: str
    port: int
    topic: str
    qos: int
    interval_s: float
    pin: str
    confidence: float
    model_dir: Path
    audio_device: int | None
    mac_address: str
    client_id: str


def configure_logging() -> logging.Logger:
    """Configure stdout + rotating file logging once."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    file_handler = RotatingFileHandler(
        LOG_DIR / "integrated.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def parse_args(argv: list[str] | None = None) -> Config:
    """Resolve configuration from flags first, environment second."""
    default_port = os.environ.get("MQTT_PORT")
    default_device = os.environ.get("AUDIO_DEVICE")
    parser = argparse.ArgumentParser(description="Smart Hygrometer - integrated system")
    parser.add_argument("--broker", default=os.environ.get("MQTT_BROKER", "###############"))
    parser.add_argument("--mqtt-port", type=int, default=int(default_port) if default_port else 1883)
    parser.add_argument("--topic", default=os.environ.get("MQTT_TOPIC", "###############"))
    parser.add_argument("--qos", type=int, choices=(0, 1, 2), default=int(os.environ.get("MQTT_QOS", "1")))
    parser.add_argument(
        "--interval", type=float, default=float(os.environ.get("SAMPLE_INTERVAL_S", "5"))
    )
    parser.add_argument("--pin", default=os.environ.get("DHT_PIN", "D4"))
    parser.add_argument(
        "--confidence",
        type=float,
        default=float(os.environ.get("KWS_CONFIDENCE", "0.999")),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("KWS_MODEL_DIR", DEFAULT_MODEL_DIR)),
    )
    parser.add_argument(
        "--device",
        type=int,
        default=int(default_device) if default_device else None,
        help="PortAudio input device index (default: system default)",
    )
    args = parser.parse_args(argv)

    mac_address = os.environ.get("DEVICE_MAC") or hex(uuid.getnode())
    return Config(
        broker=args.broker,
        port=args.mqtt_port,
        topic=args.topic,
        qos=args.qos,
        interval_s=args.interval,
        pin=args.pin,
        confidence=args.confidence,
        model_dir=args.model_dir,
        audio_device=args.device,
        mac_address=mac_address,
        client_id=f"hygrometer-{uuid.getnode():012x}",
    )


class KwsEngine:
    """ONNX keyword spotter with the same preprocessing as stage 02."""

    def __init__(self, model_dir: Path) -> None:
        frontend_path = model_dir / "Group3_frontend.onnx"
        model_path = model_dir / "Group3_model.onnx"
        for path in (frontend_path, model_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        self._resampler = torchaudio.transforms.Resample(orig_freq=SAMPLE_RATE, new_freq=TARGET_RATE)
        self._frontend = ort.InferenceSession(
            str(frontend_path), providers=["CPUExecutionProvider"]
        )
        self._model = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def predict(self, block: np.ndarray) -> tuple[str, float]:
        """Return ``(label, confidence)``; label is empty for silence."""
        root_mean_squared = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
        if root_mean_squared < RMS_GATE:
            return "", 0.0

        audio = torch.from_numpy(block.astype(np.float32)).transpose(0, 1) / 32768.0
        with torch.inference_mode():
            audio = self._resampler(audio.contiguous())
        model_input = audio.unsqueeze(0).numpy()

        features = self._frontend.run(None, {"input": model_input})[0]
        logits = self._model.run(None, {"input": features})[0]
        probabilities = softmax(logits, axis=1)[0]

        index = int(np.argmax(probabilities))
        return CLASSES[index], float(probabilities[index])


class AudioWorker(threading.Thread):
    """Consume one-second blocks off the audio thread and run the KWS.

    The queue is bounded: if inference falls behind, new blocks are dropped
    instead of growing memory or blocking PortAudio.
    """

    def __init__(self, engine: KwsEngine, state: threading.Event, threshold: float) -> None:
        super().__init__(name="kws-worker", daemon=True)
        self._engine = engine
        self._state = state
        self._threshold = threshold
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._logger = logging.getLogger(LOGGER_NAME)

    def callback(
        self, indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags
    ) -> None:
        """PortAudio callback: copy only, never infer here."""
        if status:
            self._logger.warning("Input stream reported an error: %s", status)
            return
        try:
            self._queue.put_nowait(indata.copy())
        except queue.Full:
            self._logger.debug("Inference queue full: dropping one audio block.")

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                block = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                label, confidence = self._engine.predict(block)
            except (RuntimeError, ValueError, OSError) as exc:
                self._logger.error("Voice processing failed: %s", exc)
                continue

            if not label or confidence <= self._threshold:
                continue

            if label == "up" and not self._state.is_set():
                self._state.set()
                self._logger.info("Voice command 'up' -> publishing ENABLED (p=%.4f)", confidence)
            elif label == "stop" and self._state.is_set():
                self._state.clear()
                self._logger.info("Voice command 'stop' -> publishing DISABLED (p=%.4f)", confidence)


def read_dht(device: Any, pin_name: str, logger: logging.Logger) -> tuple[Any, float | None, float | None]:
    """Read the sensor, re-initialising the driver when the GPIO line is stuck."""
    try:
        return device, device.temperature, device.humidity
    except RuntimeError as exc:
        if "Unable to set line" not in str(exc):
            raise
        logger.warning("GPIO line busy. Restarting DHT driver.")
        try:
            device.exit()
        except RuntimeError:
            pass
        time.sleep(1.0)
        new_device = adafruit_dht.DHT11(getattr(board, pin_name))
        return new_device, new_device.temperature, new_device.humidity


def build_payload(mac_address: str, temperature: float, humidity: float) -> dict[str, Any]:
    """Build the MQTT JSON envelope shared with stage 03."""
    return {
        "mac_address": mac_address,
        "timestamp": int(time.time() * 1000),
        "data": [
            {"name": "temperature", "value": int(round(temperature))},
            {"name": "humidity", "value": int(round(humidity))},
        ],
    }


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    logger = configure_logging()

    if config.broker == "###############" or config.topic == "###############":
        logger.critical("MQTT_BROKER and MQTT_TOPIC must be configured in the environment.")
        return 1

    try:
        engine = KwsEngine(config.model_dir)
        logger.info("KWS pipeline loaded from %s", config.model_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.critical("KWS initialization failed: %s", exc)
        return 1

    try:
        dht_device = adafruit_dht.DHT11(getattr(board, config.pin))
    except (OSError, RuntimeError, ValueError) as exc:
        logger.critical("Failed to initialize DHT11: %s", exc)
        return 1

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=config.client_id)

    def on_connect(
        _client: mqtt.Client,
        _userdata: Any,
        _flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: mqtt.Properties | None,
    ) -> None:
        if reason_code == 0:
            logger.info("Connected to MQTT broker %s:%s", config.broker, config.port)
        else:
            logger.error("MQTT connection refused: %s", reason_code)

    client.on_connect = on_connect

    try:
        client.connect(config.broker, config.port)
    except OSError as exc:
        logger.critical("Cannot reach MQTT broker: %s", exc)
        return 1
    client.loop_start()

    state = threading.Event()
    worker = AudioWorker(engine, state, config.confidence)

    logger.info("Voice interface ready. Publishing is DISABLED. Say 'up' or 'stop'.")

    next_tick = time.monotonic()
    was_enabled = False
    try:
        with sd.InputStream(
            device=config.audio_device,
            channels=1,
            dtype="int16",
            samplerate=SAMPLE_RATE,
            blocksize=BLOCKSIZE,
            callback=worker.callback,
        ):
            worker.start()

            while True:
                enabled = state.is_set()
                if enabled and not was_enabled:
                    # Publish immediately when the gate opens.
                    next_tick = time.monotonic()
                was_enabled = enabled

                if enabled and time.monotonic() >= next_tick:
                    try:
                        dht_device, temperature, humidity = read_dht(dht_device, config.pin, logger)
                    except RuntimeError as exc:
                        logger.warning("Sensor read failed: %s", exc)
                    else:
                        if temperature is not None and humidity is not None:
                            payload = build_payload(config.mac_address, temperature, humidity)
                            info = client.publish(config.topic, json.dumps(payload), qos=config.qos)
                            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                                logger.error("Publish failed with code %s", info.rc)
                            else:
                                logger.info(
                                    "Published T=%s C, H=%s %%",
                                    int(round(temperature)),
                                    int(round(humidity)),
                                )
                    next_tick = max(time.monotonic(), next_tick + config.interval_s)

                time.sleep(0.1)
    except KeyboardInterrupt:
        logger.info("Stopping integrated system...")
    except sd.PortAudioError as exc:
        logger.critical("Audio device error: %s", exc)
        return 1
    finally:
        state.clear()
        worker.stop()
        if worker.is_alive():
            worker.join(timeout=2.0)
        client.loop_stop()
        client.disconnect()
        try:
            dht_device.exit()
        except RuntimeError:
            pass
        logger.info("Integrated system terminated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
