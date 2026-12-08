"""Smart Hygrometer - Version 2.0.

DHT11 acquisition and Redis TimeSeries upload, gated by a custom DS-CNN
keyword spotter exported to ONNX.

The KWS pipeline replaces Whisper from stage 01:
    int16 mono 48 kHz -> float32 tensor -> 16 kHz resample
    -> MFCC frontend (ONNX FP32) -> DS-CNN (ONNX INT8) -> softmax

Control logic follows the assignment: the state changes only when the top-1
probability is strictly above the confidence threshold (default 0.999).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import adafruit_dht
import board
import numpy as np
import onnxruntime as ort
import redis
import sounddevice as sd
import torch
import torchaudio
from scipy.special import softmax

LOGGER_NAME = "SmartHygrometer"
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

CLASSES = ["stop", "up"]  # index 0 -> stop, index 1 -> up
SAMPLE_INTERVAL_S = 5.0
RMS_GATE = 500.0

data_collection_enabled = threading.Event()
resampler: torchaudio.transforms.Resample | None = None
ort_frontend: ort.InferenceSession | None = None
ort_model: ort.InferenceSession | None = None
dht_device: Any = None
redis_client: redis.Redis | None = None
mac_address = ""
confidence_threshold = 0.999


def configure_logging() -> logging.Logger:
    """Configure stdout + rotating file logging once."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    file_handler = RotatingFileHandler(
        LOG_DIR / "hygrometer.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Redis credentials and KWS options, falling back to environment variables."""
    default_port = os.environ.get("REDIS_PORT")
    default_device = os.environ.get("AUDIO_DEVICE")
    parser = argparse.ArgumentParser(description="Smart Hygrometer - Version 2.0")
    parser.add_argument("--host", type=str, default=os.environ.get("REDIS_HOST"), help="Redis host")
    parser.add_argument(
        "--port", type=int, default=int(default_port) if default_port else None, help="Redis port"
    )
    parser.add_argument("--user", type=str, default=os.environ.get("REDIS_USER"), help="Redis username")
    parser.add_argument(
        "--password", type=str, default=os.environ.get("REDIS_PASSWORD"), help="Redis password"
    )
    parser.add_argument(
        "--device",
        type=int,
        default=int(default_device) if default_device else None,
        help="PortAudio input device index (default: system default)",
    )
    parser.add_argument(
        "--pin", type=str, default=os.environ.get("DHT_PIN", "D4"), help="GPIO pin name, e.g. D4"
    )
    parser.add_argument(
        "--frontend",
        type=Path,
        default=Path(os.environ.get("KWS_FRONTEND", MODEL_DIR / "Group3_frontend.onnx")),
        help="ONNX feature extractor",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(os.environ.get("KWS_MODEL", MODEL_DIR / "Group3_model.onnx")),
        help="ONNX classifier",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=float(os.environ.get("KWS_CONFIDENCE", "0.999")),
        help="Top-1 probability required to change state",
    )
    args = parser.parse_args(argv)

    missing = [name for name in ("host", "port") if getattr(args, name) in (None, "")]
    if missing:
        parser.error(f"missing Redis configuration: {', '.join(missing)} (use flags or .env)")
    return args


def initialize_dht(pin_name: str, logger: logging.Logger) -> Any:
    """Initialise the DHT11 and perform one warm-up read."""
    try:
        device = adafruit_dht.DHT11(getattr(board, pin_name))
        try:
            _ = device.temperature
        except RuntimeError:
            pass
        return device
    except (OSError, RuntimeError, ValueError) as exc:
        logger.critical("Failed to initialize DHT11: %s", exc)
        raise


def read_dht(device: Any, pin_name: str, logger: logging.Logger) -> tuple[Any, float | None, float | None]:
    """Read the sensor, restarting the libgpiod backend if the GPIO line is stuck."""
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


def audio_callback(
    indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags
) -> None:
    """Run the KWS pipeline on each one-second block.

    A low-energy gate drops silence before the network, which avoids feeding the
    closed-set classifier pure background noise.
    """
    logger = logging.getLogger(LOGGER_NAME)

    if status:
        logger.warning("Input stream reported an error: %s", status)
        return
    if resampler is None or ort_frontend is None or ort_model is None:
        return

    try:
        root_mean_squared = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
        if root_mean_squared < RMS_GATE:
            return

        audio_tensor = torch.tensor(indata, dtype=torch.float32).transpose(0, 1) / 32768.0
        with torch.inference_mode():
            audio_resampled = resampler(audio_tensor)
        model_input = audio_resampled.unsqueeze(0).numpy()

        features = ort_frontend.run(None, {"input": model_input})[0]
        logits = ort_model.run(None, {"input": features})[0]

        probabilities = softmax(logits, axis=1)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = CLASSES[predicted_index]
        confidence = float(probabilities[predicted_index])

        logger.info("Probability STOP: %.6f | UP: %.6f", probabilities[0], probabilities[1])
        if confidence <= confidence_threshold:
            return

        if predicted_label == "stop" and data_collection_enabled.is_set():
            data_collection_enabled.clear()
            logger.info("Data collection DISABLED.")
        elif predicted_label == "up" and not data_collection_enabled.is_set():
            data_collection_enabled.set()
            logger.info("Data collection ENABLED.")
    except (RuntimeError, ValueError, OSError) as exc:
        logger.error("Voice processing failed: %s", exc)


def main(argv: list[str] | None = None) -> int:
    global resampler, ort_frontend, ort_model, dht_device, redis_client, mac_address
    global confidence_threshold

    args = parse_args(argv)
    logger = configure_logging()
    confidence_threshold = args.confidence

    logger.info("Initializing Smart Hygrometer...")
    try:
        dht_device = initialize_dht(args.pin, logger)
    except (OSError, RuntimeError, ValueError):
        return 1

    mac_address = os.environ.get("DEVICE_MAC") or hex(uuid.getnode())
    logger.info("Device MAC: %s", mac_address)

    try:
        logger.info("Connecting to Redis at %s:%s ...", args.host, args.port)
        redis_client = redis.Redis(
            host=args.host,
            port=args.port,
            username=args.user,
            password=args.password,
            decode_responses=True,
        )
        redis_client.ping()
        logger.info("Redis connection established.")
    except redis.RedisError as exc:
        logger.critical("Redis initialization failed: %s", exc)
        return 1

    try:
        for path in (args.frontend, args.model):
            if not path.is_file():
                raise FileNotFoundError(path)
        resampler = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000)
        session_options = ort.SessionOptions()
        ort_frontend = ort.InferenceSession(
            str(args.frontend), sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        ort_model = ort.InferenceSession(
            str(args.model), sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        logger.info("KWS pipeline loaded: %s + %s", args.frontend.name, args.model.name)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.critical("Model initialization failed: %s", exc)
        return 1

    logger.info("Voice interface ready. Data collection is DISABLED.")
    logger.info("Say 'up' to start or 'stop' to pause data logging.")

    try:
        with sd.InputStream(
            device=args.device,
            channels=1,
            dtype="int16",
            samplerate=48000,
            blocksize=48000,
            callback=audio_callback,
        ):
            last_measure_time = 0.0
            while True:
                if data_collection_enabled.is_set() and (
                    time.monotonic() - last_measure_time >= SAMPLE_INTERVAL_S
                ):
                    last_measure_time = time.monotonic()
                    try:
                        dht_device, temperature, humidity = read_dht(dht_device, args.pin, logger)
                    except RuntimeError as exc:
                        logger.error("DHT runtime error: %s", exc)
                        time.sleep(0.5)
                        continue

                    if temperature is None or humidity is None:
                        logger.warning("Sensor read returned no value. Retrying next cycle.")
                        continue

                    timestamp_ms = int(time.time() * 1000)
                    try:
                        if redis_client is None:
                            continue
                        redis_client.ts().add(f"{mac_address}:temperature", timestamp_ms, temperature)
                        redis_client.ts().add(f"{mac_address}:humidity", timestamp_ms, humidity)
                        logger.info("Uploaded data -> T=%s C, H=%s %%", temperature, humidity)
                    except redis.RedisError as exc:
                        logger.error("Redis upload failed: %s", exc)

                time.sleep(0.1)
    except KeyboardInterrupt:
        logger.info("Stopping...")
    except sd.PortAudioError as exc:
        logger.critical("Audio device error: %s", exc)
        return 1
    finally:
        data_collection_enabled.clear()
        if dht_device is not None:
            try:
                dht_device.exit()
            except RuntimeError:
                pass
        if redis_client is not None:
            redis_client.close()
        logger.info("System shutdown.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
