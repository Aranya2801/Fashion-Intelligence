"""
Real weather via the Open-Meteo forecast API (free, no API key).
https://open-meteo.com/en/docs

The client is async, has a short in-process TTL cache and raises
`WeatherUnavailable` instead of inventing data when the API cannot be reached.
"""
from __future__ import annotations

import time
from datetime import UTC, datetime

import httpx

from ai.core.types import WeatherContext

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"


class WeatherUnavailable(RuntimeError):
    pass


class OpenMeteoClient:
    def __init__(self, timeout: float = 6.0, ttl_s: int = 900, transport: httpx.AsyncBaseTransport | None = None):
        self._timeout = timeout
        self._ttl = ttl_s
        self._cache: dict[tuple[float, float], tuple[float, WeatherContext]] = {}
        self._transport = transport

    async def current(self, latitude: float, longitude: float) -> WeatherContext:
        key = (round(latitude, 2), round(longitude, 2))
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < self._ttl:
            return hit[1]
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": ",".join([
                "temperature_2m", "apparent_temperature", "relative_humidity_2m",
                "precipitation", "wind_speed_10m", "is_day",
            ]),
            "hourly": "precipitation_probability",
            "forecast_days": 1,
            "timezone": "auto",
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as c:
                r = await c.get(OPEN_METEO_URL, params=params)
                r.raise_for_status()
                data = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise WeatherUnavailable(f"Open-Meteo request failed: {exc}") from exc

        cur = data.get("current") or {}
        probs = (data.get("hourly") or {}).get("precipitation_probability") or [0]
        try:
            wc = WeatherContext(
                temperature_c=float(cur["temperature_2m"]),
                apparent_temperature_c=float(cur["apparent_temperature"]),
                relative_humidity=float(cur.get("relative_humidity_2m", 50)),
                precipitation_mm=float(cur.get("precipitation", 0.0)),
                precipitation_probability=float(max(p for p in probs if p is not None) if probs else 0),
                wind_kmh=float(cur.get("wind_speed_10m", 0.0)),
                is_day=bool(cur.get("is_day", 1)),
                observed_at=datetime.now(UTC),
            )
        except (KeyError, TypeError) as exc:
            raise WeatherUnavailable(f"Unexpected Open-Meteo payload: {exc}") from exc
        self._cache[key] = (time.time(), wc)
        return wc

    async def geocode(self, city: str) -> tuple[float, float, str]:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as c:
                r = await c.get(GEOCODE_URL, params={"name": city, "count": 1})
                r.raise_for_status()
                res = (r.json().get("results") or [])
        except httpx.HTTPError as exc:
            raise WeatherUnavailable(f"Geocoding failed: {exc}") from exc
        if not res:
            raise WeatherUnavailable(f"City not found: {city}")
        top = res[0]
        return float(top["latitude"]), float(top["longitude"]), f"{top['name']}, {top.get('country', '')}"
