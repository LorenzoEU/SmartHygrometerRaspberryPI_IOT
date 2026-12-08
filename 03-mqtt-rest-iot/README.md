# Stage 03 — MQTT and REST IoT pipeline

The sensor path is split into independent roles: the Raspberry Pi publishes, the cloud
subscriber stores, the REST API reads.

## Components

| Component | Runtime | Responsibility |
|---|---|---|
| `rpi/publisher.py` | Raspberry Pi | Read DHT11 every interval, build the JSON envelope, publish over MQTT |
| `cloud/subscriber.ipynb` | notebook host | Subscribe to the topic, validate the payload, append to Redis TimeSeries |
| `cloud/rest_server.ipynb` | notebook host | CherryPy API: status, sensor registry, historical data |
| `cloud/rest_client.ipynb` | notebook host | Check status, register the node, retrieve the latest 10 samples, plot both series |

## Why MQTT for the uplink

- Compact binary header: lower bandwidth than HTTP for the same payload.
- Publish/subscribe decouples producer and consumers; the Pi does not know the storage
  or visualization services.
- A persistent TCP connection avoids a TCP handshake per sample.
- QoS levels can trade latency for delivery guarantees (the implementation defaults to
  QoS 1; the original course run used the client default, QoS 0).

## Message schema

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

`timestamp` is Unix time in milliseconds, generated on the device. Values are rounded to
integers because the DHT11 resolution is 1 °C and 1 %RH, matching the assignment schema.

## Storage model

Two Redis TimeSeries per device:

```
<mac_address>:temperature
<mac_address>:humidity
```

Retention is applied explicitly at series creation (24 h by default) by both the
subscriber and `POST /sensors`. Letting `TS.ADD` auto-create the keys would give them
unlimited retention and silently bypass the API policy.

## REST API

| Method | Endpoint | Behaviour |
|---|---|---|
| GET | `/status` | `{"status": "online"}` |
| GET | `/sensors` | List registered devices with sample and retention metadata |
| POST | `/sensors` | Create both series, 201; 400 missing MAC; 409 already exists |
| GET | `/sensor/{mac}` | Series metadata |
| PUT | `/sensor/{mac}` | Update retention for both series |
| DELETE | `/sensor/{mac}` | Delete both series, 404 if absent |
| GET | `/data/{mac}?count=N` | Chronological historical data, 200/400/404 |

`GET /data/{mac}` is the resource required by Work 3. It is read-only, so GET is the
correct method: safe, idempotent, cacheable, and able to express 400/404 through
standard status codes without a request body.

The implementation enforces:

- `count` required, positive, and capped at 1000;
- both series must exist, otherwise 404 (no mismatched arrays);
- `REVRANGE` output reversed to chronological order;
- `scan_iter` instead of blocking `KEYS`;
- `Content-Type: application/json`;
- rollback of partially created series on `POST /sensors`.

## Observed run

| Metric | Value |
|---|---|
| Messages received | 52 |
| Observation window | 336.3 s |
| Mean inter-arrival | 6.59 s (nominal 5 s) |
| Modal inter-arrival | 5.255 s |
| Intervals > 6 s | 11 of 51 |
| Temperature range | 23.5 – 31.4 °C |
| Humidity range | 24 – 86 %RH |

The mode of 5.255 s comes from a five-second sleep placed after a blocking sensor read
and publish. The publisher in this repository schedules the next tick on a monotonic
clock, so the interval no longer accumulates the read time.

The MQTT topic is read from the environment; a public broker exposes every subscriber to
every publisher on the same topic, so the topic is not stored in source.
