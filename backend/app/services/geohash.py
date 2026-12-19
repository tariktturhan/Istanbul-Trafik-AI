"""Precision-6 geohash helpers aligned with the frozen XGBoost cell inventory.

The public OSRM line is chopped into cells with the same base32 alphabet and
bit interleaving the ``xgb_v003`` geohashes were trained on (no ``a/i/l/o``).
"""

from __future__ import annotations

import math
from typing import Final

_BASE32: Final[str] = "0123456789bcdefghjkmnpqrstuvwxyz"
_BASE32_INDEX: Final[dict[str, int]] = {char: index for index, char in enumerate(_BASE32)}
_EARTH_RADIUS_M: Final[float] = 6_371_000.0


def encode(latitude: float, longitude: float, precision: int = 6) -> str:
    """Geohash of ``precision`` characters. Even bits are longitude."""
    if precision < 1:
        raise ValueError("precision must be at least 1")
    lat_range = [-90.0, 90.0]
    lon_range = [-180.0, 180.0]
    bits = 0
    bit_count = 0
    even = True
    chars: list[str] = []
    while len(chars) < precision:
        if even:
            mid = (lon_range[0] + lon_range[1]) / 2.0
            if longitude >= mid:
                bits = (bits << 1) | 1
                lon_range[0] = mid
            else:
                bits <<= 1
                lon_range[1] = mid
        else:
            mid = (lat_range[0] + lat_range[1]) / 2.0
            if latitude >= mid:
                bits = (bits << 1) | 1
                lat_range[0] = mid
            else:
                bits <<= 1
                lat_range[1] = mid
        even = not even
        bit_count += 1
        if bit_count == 5:
            chars.append(_BASE32[bits])
            bits = 0
            bit_count = 0
    return "".join(chars)


def decode_bounds(geohash: str) -> tuple[float, float, float, float]:
    """``(lat_min, lat_max, lon_min, lon_max)`` of a geohash cell."""
    lat_range = [-90.0, 90.0]
    lon_range = [-180.0, 180.0]
    even = True
    for char in geohash.strip().lower():
        try:
            index = _BASE32_INDEX[char]
        except KeyError as exc:
            raise ValueError(f"invalid geohash character {char!r}") from exc
        for mask in (16, 8, 4, 2, 1):
            if even:
                mid = (lon_range[0] + lon_range[1]) / 2.0
                if index & mask:
                    lon_range[0] = mid
                else:
                    lon_range[1] = mid
            else:
                mid = (lat_range[0] + lat_range[1]) / 2.0
                if index & mask:
                    lat_range[0] = mid
                else:
                    lat_range[1] = mid
            even = not even
    return lat_range[0], lat_range[1], lon_range[0], lon_range[1]


def decode_center(geohash: str) -> tuple[float, float]:
    """``(latitude, longitude)`` at the centre of ``geohash``."""
    lat_min, lat_max, lon_min, lon_max = decode_bounds(geohash)
    return (lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0


def neighbors(geohash: str) -> tuple[str, ...]:
    """Up to eight adjacent cells of the same precision."""
    lat_min, lat_max, lon_min, lon_max = decode_bounds(geohash)
    lat = (lat_min + lat_max) / 2.0
    lon = (lon_min + lon_max) / 2.0
    # Step slightly past the edge so the sample lands inside the neighbour,
    # not on the boundary (encode assigns the boundary to the upper cell).
    step_lat = (lat_max - lat_min) * 1.01
    step_lon = (lon_max - lon_min) * 1.01
    precision = len(geohash)
    found: list[str] = []
    for row in (-1, 0, 1):
        for col in (-1, 0, 1):
            if row == 0 and col == 0:
                continue
            code = encode(lat + row * step_lat, lon + col * step_lon, precision)
            if code != geohash and code not in found:
                found.append(code)
    return tuple(found)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    h = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def path_length_m(coordinates: list[list[float]]) -> float:
    """Length of a ``[lon, lat]`` polyline in meters."""
    total = 0.0
    for start, end in zip(coordinates, coordinates[1:]):
        total += haversine_m(start[1], start[0], end[1], end[0])
    return total
