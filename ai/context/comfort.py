"""
Thermal comfort model (separate from style).

Ensemble insulation
    I_cl = 0.835 · Σ I_clu,i + 0.161            (McCullough et al.; ISO 9920 §C)

Required insulation
    For an adult walking outdoors (~2 met) we approximate the insulation
    needed for thermal neutrality with a piecewise-linear fit to the IREQ
    neutral curve (ISO 11079) in the 0–30 °C apparent-temperature range:

        I_req(T) = clamp( (27 − T) / 10 , 0.30, 3.0 )   [clo]

    This is a deliberate simplification documented in
    docs/methodology/comfort.md; it is used for *ranking*, not for safety.

Comfort score
    Gaussian penalty on the clo gap, plus humidity, rain and wind modifiers:
        S = 100 · exp(−(ΔI / σ)²) − P_humid − P_rain − P_wind
    with σ = 0.45 clo when over-dressed and 0.35 clo when under-dressed
    (being cold is penalised slightly faster than being warm).
"""
from __future__ import annotations

import math

from ai.core.types import DimensionScore, Evidence, Outfit, Slot, WeatherContext

# Materials that hold moisture / feel worse in humid heat.
_HUMID_BAD = {"wool", "leather", "synthetic leather", "polyester", "fleece", "suede", "nylon"}
_BREATHABLE = {"linen", "cotton", "seersucker", "chambray"}


def ensemble_clo(outfit: Outfit) -> float:
    total = sum(g.clo for g in outfit.items)
    return 0.835 * total + 0.161


def required_clo(apparent_temp_c: float) -> float:
    return float(min(3.0, max(0.30, (27.0 - apparent_temp_c) / 10.0)))


def comfort_score(outfit: Outfit, weather: WeatherContext) -> DimensionScore:
    ev: list[Evidence] = []
    icl = ensemble_clo(outfit)
    ireq = required_clo(weather.apparent_temperature_c)
    gap = icl - ireq
    sigma = 0.45 if gap > 0 else 0.35
    base = 100.0 * math.exp(-((gap / sigma) ** 2))
    state = "well matched" if abs(gap) < 0.2 else ("too warm" if gap > 0 else "too light")
    ev.append(Evidence(
        dimension="comfort", rule="clo_balance", effect=round(base - 100, 1),
        text=(f"Ensemble insulation ≈ {icl:.2f} clo vs ≈ {ireq:.2f} clo needed at "
              f"{weather.apparent_temperature_c:.0f}°C feels-like — {state}."),
    ))
    score = base

    # Humidity: heavy, non-breathable materials in warm humid air.
    if weather.relative_humidity > 65 and weather.apparent_temperature_c > 24:
        bad = [g for g in outfit.items if (g.material or "").lower() in _HUMID_BAD]
        good = [g for g in outfit.items if (g.material or "").lower() in _BREATHABLE]
        p = min(18.0, 6.0 * len(bad)) - min(6.0, 2.0 * len(good))
        if p > 0:
            score -= p
            ev.append(Evidence(
                dimension="comfort", rule="humidity_material", effect=-round(p, 1),
                text=(f"{weather.relative_humidity:.0f}% humidity: "
                      f"{', '.join(g.label() for g in bad)} will trap heat."),
            ))

    # Rain: water-sensitive pieces (suede, canvas) when rain is likely.
    rain_likely = weather.precipitation_mm > 0.3 or weather.precipitation_probability >= 50
    if rain_likely:
        sens = [g for g in outfit.items if g.water_sensitive]
        if sens:
            p = 12.0 * len(sens)
            score -= p
            ev.append(Evidence(
                dimension="comfort", rule="rain_sensitive", effect=-p,
                text=f"Rain is likely; {', '.join(g.label() for g in sens)} is water-sensitive.",
            ))
        if not outfit.first(Slot.OUTERWEAR) and weather.apparent_temperature_c < 22:
            score -= 6
            ev.append(Evidence(dimension="comfort", rule="rain_no_layer", effect=-6,
                               text="Rain expected and there is no outer layer."))

    # Wind chill on light ensembles.
    if weather.wind_kmh > 30 and icl < 0.7:
        score -= 6
        ev.append(Evidence(dimension="comfort", rule="wind_exposure", effect=-6,
                           text=f"Strong wind ({weather.wind_kmh:.0f} km/h) for a light outfit."))

    return DimensionScore(dimension="comfort", score=round(max(0.0, min(100.0, score)), 1), evidence=ev)


def season_for(lat: float | None, month: int) -> str:
    """Meteorological season, hemisphere-aware. Tropics map to wet/dry-agnostic labels."""
    north = (lat or 0) >= 0
    seasons = ["winter", "winter", "spring", "spring", "spring", "summer",
               "summer", "summer", "autumn", "autumn", "autumn", "winter"]
    s = seasons[month - 1]
    if not north:
        s = {"winter": "summer", "summer": "winter", "spring": "autumn", "autumn": "spring"}[s]
    return s
