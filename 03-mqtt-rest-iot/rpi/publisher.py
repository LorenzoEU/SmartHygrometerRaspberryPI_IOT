"""Smart Hygrometer - Version 3.0 MQTT publisher.

Reads the DHT11 every publishing interval and pushes a JSON measurement to a
public MQTT broker. The Raspberry Pi holds no database credentials: storage is
the subscriber's responsibility.

Message schema:
    {
      "mac_address": "0x...",
      "timestamp": 1767882218545,
      "data": [
        {"name": "temperature", "value": 26},
        {"name": "humidity", "value": 28}
      ]
    }
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import adafruit_dht
import board
import paho.mqtt.client as mqtt

LOGGER_NAME = "HygrometerPublisher"
LOG_DIR = Path(__file__).resolve().parent / "logs"


@dataclass(frozen=True)
class PublisherConfig:
    """Static configuration resolved from flags and environment variables."""

    broker: str
    port: int
    topic: str
    qos: int
    interval_s: float
    pin: str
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
        LOG_DIR / "publisher.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def parse_args(argv: list[str] | None = None) -> PublisherConfig:
    """Resolve configuration from flags first, environment second."""
    default_port = os.environ.get("MQTT_PORT")
    parser = argparse.ArgumentParser(description="Smart Hygrometer - Version 3.0 publisher")
    parser.add_argument("--broker", default=os.environ.get("MQTT_BROKER", "###############"))
    parser.add_argument(
        "--mqtt-port", type=int, default=int(default_port) if default_port else 1883
    )
    parser.add_argument("--topic", default=os.environ.get("MQTT_TOPIC", "###############"))
    parser.add_argument("--qos", type=int, choices=(0, 1, 2), default=int(os.environ.get("MQTT_QOS", "1")))
    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.environ.get("SAMPLE_INTERVAL_S", "5")),
    )
    parser.add_argument("--pin", default=os.environ.get("DHT_PIN", "D4"))
    args = parser.parse_args(argv)

    mac_address = os.environ.get("DEVICE_MAC") or hex(uuid.getnode())
    client_id = f"hygrometer-{uuid.getnode():012x}"
    return PublisherConfig(
        broker=args.broker,
        port=args.mqtt_port,
        topic=args.topic,
        qos=args.qos,
        interval_s=args.interval,
        pin=args.pin,
        mac_address=mac_address,
        client_id=client_id,
    )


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
    """Build the JSON payload required by the assignment schema.

    The DHT11 resolves 1 C and 1 %RH, so values are rounded to integers.
    """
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

    def on_disconnect(
        _client: mqtt.Client,
        _userdata: Any,
        _flags: mqtt.DisconnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: mqtt.Properties | None,
    ) -> None:
        if reason_code != 0:
            logger.warning("Unexpected MQTT disconnect: %s", reason_code)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.reconnect_delay_set(min_delay=1, max_delay=30)

    try:
        client.connect(config.broker, config.port)
    except OSError as exc:
        logger.critical("Cannot reach MQTT broker: %s", exc)
        return 1

    client.loop_start()
    logger.info(
        "Publishing every %.2fs to topic '%s' (QoS %d), device %s",
        config.interval_s,
        config.topic,
        config.qos,
        config.mac_address,
    )

    next_tick = time.monotonic()
    try:
        while True:
            try:
                dht_device, temperature, humidity = read_dht(dht_device, config.pin, logger)
            except RuntimeError as exc:
                # DHT11 checksum errors are expected: skip the sample, keep the cadence.
                logger.warning("Sensor read failed: %s", exc)
            else:
                if temperature is None or humidity is None:
                    logger.warning("Sensor returned no value. Skipping sample.")
                else:
                    payload = build_payload(config.mac_address, temperature, humidity)
                    info = client.publish(config.topic, json.dumps(payload), qos=config.qos)
                    if info.rc != mqtt.MQTT_ERR_SUCCESS:
                        logger.error("Publish failed with code %s", info.rc)
                    else:
                        logger.info(
                            "Published T=%s C, H=%s %%", int(round(temperature)), int(round(humidity))
                        )

            next_tick += config.interval_s
            remaining = next_tick - time.monotonic()
            if remaining < 0:
                # Fell behind (slow broker or read): resynchronise instead of bursting.
                next_tick = time.monotonic()
                remaining = 0.0
            time.sleep(remaining)
    except KeyboardInterrupt:
        logger.info("Stopping publisher...")
    finally:
        client.loop_stop()
        client.disconnect()
        try:
            dht_device.exit()
        except RuntimeError:
            pass
        logger.info("Publisher terminated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
