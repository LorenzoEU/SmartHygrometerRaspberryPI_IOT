"""Smart Hygrometer - Version 1.0.

Whisper-tiny voice user interface over a DHT11 sensor, writing directly to
Redis TimeSeries.

This script is preserved as the baseline measured in Work 1. The ASR inference
runs inside the PortAudio callback, so a one-second audio block keeps the audio
thread busy for the whole inference latency. That design flaw is intentional
here: it is the measured starting point that motivates the custom keyword
spotter in stage 02.
"""

from __future__ import annotations

import argparse
import logging
import os
import string
import subprocess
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
import redis
import sounddevice as sd
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

LOGGER_NAME = "SmartHygrometer"
LOG_DIR = Path(__file__).resolve().parent / "logs"
SAMPLE_INTERVAL_S = 5.0

# Shared with the PortAudio callback thread. threading.Event keeps the toggle
# atomic and avoids a plain global boolean read/modify race.
data_collection_enabled = threading.Event()
processor: WhisperProcessor | None = None
model: WhisperForConditionalGeneration | None = None
resampler: torchaudio.transforms.Resample | None = None
dht_device: Any = None
redis_client: redis.Redis | None = None
mac_address = ""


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
    """Parse Redis credentials and hardware options.

    Flags take precedence over environment variables, so the same script works
    both with an explicit command line and with a local .env file.
    """
    parser = argparse.ArgumentParser(description="Smart Hygrometer - Version 1.0")
    parser.add_argument("--host", type=str, default=os.environ.get("REDIS_HOST"), help="Redis host")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ["REDIS_PORT"]) if os.environ.get("REDIS_PORT") else None,
        help="Redis port",
    )
    parser.add_argument("--user", type=str, default=os.environ.get("REDIS_USER"), help="Redis username")
    parser.add_argument(
        "--password", type=str, default=os.environ.get("REDIS_PASSWORD"), help="Redis password"
    )
    parser.add_argument(
        "--device",
        type=int,
        default=int(os.environ["AUDIO_DEVICE"]) if os.environ.get("AUDIO_DEVICE") else None,
        help="PortAudio input device index (default: system default)",
    )
    parser.add_argument(
        "--pin", type=str, default=os.environ.get("DHT_PIN", "D4"), help="GPIO pin name, e.g. D4"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="openai/whisper-tiny.en",
        help="Hugging Face Whisper checkpoint",
    )
    args = parser.parse_args(argv)

    missing = [name for name in ("host", "port") if getattr(args, name) in (None, "")]
    if missing:
        parser.error(f"missing Redis configuration: {', '.join(missing)} (use flags or .env)")
    return args


def read_dht(device: Any, pin_name: str, logger: logging.Logger) -> tuple[Any, float | None, float | None]:
    """Read the sensor, restarting the libgpiod backend if the line is stuck.

    The DHT driver occasionally leaves the GPIO line claimed after a failed
    transfer. Restarting the pulseio helper process recovers the sensor without
    restarting the whole application.
    """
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
        subprocess.run(["pkill", "-f", "libgpiod_pulsein64"], check=False)
        time.sleep(1.0)
        new_device = adafruit_dht.DHT11(getattr(board, pin_name))
        return new_device, new_device.temperature, new_device.humidity


def audio_callback(
    indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags
) -> None:
    """Transcribe a one-second block and toggle data collection on 'up'/'stop'."""
    logger = logging.getLogger(LOGGER_NAME)

    if status:
        logger.warning("Input stream reported an error: %s", status)
        return
    if processor is None or model is None or resampler is None:
        return

    try:
        audio_tensor = torch.tensor(indata, dtype=torch.float32).transpose(0, 1) / 32768.0
        audio_resampled = resampler(audio_tensor).squeeze(0)
        with torch.inference_mode():
            input_features = processor(
                audio_resampled, sampling_rate=16000, return_tensors="pt"
            ).input_features
            predicted_ids = model.generate(input_features)
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        command = transcription.strip().translate(str.maketrans("", "", string.punctuation)).lower()

        if command:
            logger.info("VUI detected command: '%s'", command)

        if command == "up" and not data_collection_enabled.is_set():
            logger.info("Voice command 'up' detected ---> data collection ENABLED")
            data_collection_enabled.set()
        elif command == "stop" and data_collection_enabled.is_set():
            logger.info("Voice command 'stop' detected ---> data collection DISABLED")
            data_collection_enabled.clear()
    except (RuntimeError, ValueError, OSError) as exc:
        logger.error("Voice processing failed: %s", exc)


def main(argv: list[str] | None = None) -> int:
    global processor, model, resampler, dht_device, redis_client, mac_address

    args = parse_args(argv)
    logger = configure_logging()

    if args.password and any("--password" in arg for arg in sys.argv):
        logger.warning("Redis password passed on the command line is visible in the process list.")

    logger.info("Initializing Smart Hygrometer...")
    try:
        logger.info("Loading Whisper model: %s", args.model)
        processor = WhisperProcessor.from_pretrained(args.model)
        model = WhisperForConditionalGeneration.from_pretrained(args.model)
        resampler = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000)

        logger.info("Initializing DHT11 sensor on %s...", args.pin)
        dht_device = adafruit_dht.DHT11(getattr(board, args.pin))

        mac_address = os.environ.get("DEVICE_MAC") or hex(uuid.getnode())
        logger.info("Device MAC address: %s", mac_address)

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
    except (OSError, RuntimeError, ValueError, redis.RedisError) as exc:
        logger.critical("Initialization failed: %s", exc)
        return 1

    logger.info("Voice interface ready. Data collection is DISABLED.")
    logger.info("Say 'up' to start sampling or 'stop' to pause.")

    try:
        with sd.InputStream(
            device=args.device,
            channels=1,
            dtype="int16",
            samplerate=48000,
            blocksize=48000,
            callback=audio_callback,
        ):
            logger.info("Audio input stream started. Listening for voice commands...")
            last_measure_time = 0.0

            while True:
                try:
                    if data_collection_enabled.is_set() and (
                        time.monotonic() - last_measure_time >= SAMPLE_INTERVAL_S
                    ):
                        last_measure_time = time.monotonic()
                        try:
                            dht_device, temperature, humidity = read_dht(
                                dht_device, args.pin, logger
                            )
                        except RuntimeError as exc:
                            logger.error("DHT sensor error: %s", exc)
                            time.sleep(1.0)
                            continue

                        if temperature is None or humidity is None:
                            logger.warning("Sensor read returned no value. Retrying next cycle.")
                            continue

                        timestamp_ms = int(time.time() * 1000)
                        if redis_client is None:
                            continue
                        redis_client.ts().add(f"{mac_address}:temperature", timestamp_ms, temperature)
                        redis_client.ts().add(f"{mac_address}:humidity", timestamp_ms, humidity)
                        logger.info("Uploaded data -> T=%s C, H=%s %%", temperature, humidity)
                    else:
                        time.sleep(0.2)
                except KeyboardInterrupt:
                    logger.info("Keyboard interrupt received. Exiting...")
                    break
                except redis.RedisError as exc:
                    logger.error("Redis upload failed: %s", exc)
                    time.sleep(1.0)
                except RuntimeError as exc:
                    logger.error("DHT runtime error: %s", exc)
                    time.sleep(1.0)

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Shutting down...")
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
        logger.info("Smart Hygrometer terminated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
