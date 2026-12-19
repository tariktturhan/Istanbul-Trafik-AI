"""Turn-by-turn manoeuvres from OSRM ``legs[].steps`` with Turkish instructions.

OSRM manoeuvre types are folded onto a small set the mobile banner can draw
(``turn``, ``depart``, ``arrive``, ``roundabout``, ``merge``, ``fork``,
``continue``); the instruction text keeps the finer distinction (on-ramp,
off-ramp, end of road, roundabout exit number).
"""

from __future__ import annotations

import math
import re
from typing import get_args

from app.schemas.route import ManeuverModifier, ManeuverType, NavigationStep
from app.services.geohash import haversine_m

ARRIVE_TEXT = "Hedefe ulaştınız"
_SEPARATOR = " • "
_MODIFIERS: frozenset[str] = frozenset(get_args(ManeuverModifier))
_REF_PATTERN = re.compile(r"^([A-Za-zÇĞİÖŞÜçğıöşü]+)[\s-]*(\d+[A-Za-z]?)$")

_KIND: dict[str, ManeuverType] = {
    "depart": "depart",
    "arrive": "arrive",
    "turn": "turn",
    "end of road": "turn",
    "merge": "merge",
    "on ramp": "merge",
    "off ramp": "fork",
    "fork": "fork",
    "roundabout": "roundabout",
    "rotary": "roundabout",
    "roundabout turn": "roundabout",
    "exit roundabout": "roundabout",
    "exit rotary": "roundabout",
}

_TURN = {
    "left": "Sola dönün",
    "right": "Sağa dönün",
    "slight left": "Hafif sola dönün",
    "slight right": "Hafif sağa dönün",
    "sharp left": "Keskin sola dönün",
    "sharp right": "Keskin sağa dönün",
    "straight": "Düz devam edin",
    "uturn": "U dönüşü yapın",
}
_CONTINUE = {
    "left": "Sola doğru devam edin",
    "right": "Sağa doğru devam edin",
    "slight left": "Hafif soldan devam edin",
    "slight right": "Hafif sağdan devam edin",
    "sharp left": "Keskin sola doğru devam edin",
    "sharp right": "Keskin sağa doğru devam edin",
    "uturn": "U dönüşü yapın",
}
_COMPASS = ("Kuzey", "Kuzeydoğu", "Doğu", "Güneydoğu", "Güney", "Güneybatı", "Batı", "Kuzeybatı")


def navigation_steps_from_osrm(route: dict) -> list[NavigationStep]:
    """Every OSRM step with a usable manoeuvre location, indexed across legs."""
    steps: list[NavigationStep] = []
    legs = route.get("legs") or []
    for leg_index, leg in enumerate(legs):
        if not isinstance(leg, dict):
            continue
        for raw in leg.get("steps") or []:
            if not isinstance(raw, dict):
                continue
            maneuver = raw.get("maneuver") if isinstance(raw.get("maneuver"), dict) else {}
            kind = str(maneuver.get("type") or "")
            # Multi-leg routes repeat arrive/depart at every via point; keep only the trip ends.
            if kind == "arrive" and leg_index < len(legs) - 1:
                continue
            if kind == "depart" and leg_index > 0:
                continue
            location = _lat_lon(maneuver.get("location"))
            if location is None:
                continue
            steps.append(_step(len(steps), raw, maneuver, kind, location))
    return steps


def direct_steps(coordinates: list[list[float]], duration_s: float) -> list[NavigationStep]:
    """Depart and arrive for the straight-line fallback, so navigation still has a target."""
    if len(coordinates) < 2:
        return []
    (lon0, lat0), (lon1, lat1) = coordinates[0][:2], coordinates[-1][:2]
    distance = haversine_m(lat0, lon0, lat1, lon1)
    return [
        NavigationStep(
            index=0,
            instruction_tr=f"{_compass(_bearing(lat0, lon0, lat1, lon1))} yönünde ilerleyin",
            maneuver_type="depart",
            distance_m=round(distance, 1),
            duration_s=round(max(duration_s, 0.0), 1),
            location=[round(lat0, 6), round(lon0, 6)],
        ),
        NavigationStep(
            index=1,
            instruction_tr=ARRIVE_TEXT,
            maneuver_type="arrive",
            distance_m=0.0,
            duration_s=0.0,
            location=[round(lat1, 6), round(lon1, 6)],
        ),
    ]


def turkish_instruction(
    kind: str, modifier: str | None, exit_number: int | None, street: str, bearing: float | None = None
) -> str:
    """Spoken Turkish manoeuvre, with ``street`` appended after a bullet when known."""
    if kind == "arrive":
        return ARRIVE_TEXT
    side = _side(modifier)
    if kind == "depart":
        text = f"{_compass(bearing)} yönünde ilerleyin" if bearing is not None else "Yola çıkın"
    elif kind in ("roundabout", "rotary"):
        text = f"Döner kavşaktan {exit_number}. çıkıştan çıkın" if exit_number else "Döner kavşağa girin"
    elif kind == "roundabout turn":
        text = f"Döner kavşakta {side}a dönün" if side else "Döner kavşaktan devam edin"
    elif kind in ("exit roundabout", "exit rotary"):
        text = "Döner kavşaktan çıkın"
    elif kind == "end of road":
        text = f"Yolun sonunda {side}a dönün" if side else "Yolun sonunda dönün"
    elif kind == "fork":
        text = f"Yol ayrımında {side}dan devam edin" if side else "Yol ayrımında düz devam edin"
    elif kind == "merge":
        text = f"{side.capitalize()}dan trafiğe katılın" if side else "Trafiğe katılın"
    elif kind == "on ramp":
        text = f"{side.capitalize()}daki bağlantı yoluna girin" if side else "Bağlantı yoluna girin"
    elif kind == "off ramp":
        text = f"{side.capitalize()}daki çıkışı kullanın" if side else "Çıkışı kullanın"
    elif kind == "turn":
        text = _TURN.get(modifier or "", "Dönün")
    else:
        # continue, new name, notification, use lane
        text = _CONTINUE.get(modifier or "", "Düz devam edin")
    return f"{text}{_SEPARATOR}{street}" if street else text


def _step(index: int, raw: dict, maneuver: dict, kind: str, location: list[float]) -> NavigationStep:
    modifier_raw = str(maneuver.get("modifier") or "")
    modifier = modifier_raw if modifier_raw in _MODIFIERS else None
    street = _street_label(raw)
    bearing = _float(maneuver.get("bearing_after")) if kind == "depart" else None
    exit_number = _int(maneuver.get("exit")) if kind in ("roundabout", "rotary") else None
    return NavigationStep(
        index=index,
        instruction_tr=turkish_instruction(kind, modifier, exit_number, street, bearing),
        maneuver_type=_KIND.get(kind, "continue"),
        modifier=modifier,  # type: ignore[arg-type]
        street_name=street,
        distance_m=round(max(_float(raw.get("distance")) or 0.0, 0.0), 1),
        duration_s=round(max(_float(raw.get("duration")) or 0.0, 0.0), 1),
        location=location,
    )


def _street_label(step: dict) -> str:
    """Street name, else the first road ref as 'D-100'."""
    name = str(step.get("name") or "").strip()
    if name:
        return name
    ref = str(step.get("ref") or "").split(";")[0].strip()
    match = _REF_PATTERN.match(ref) if ref else None
    return f"{match.group(1).upper()}-{match.group(2)}" if match else ref


def _side(modifier: str | None) -> str:
    """'sağ' / 'sol' stem for suffixes like 'sağa', 'soldan'."""
    if modifier and modifier.endswith("right"):
        return "sağ"
    if modifier and modifier.endswith("left"):
        return "sol"
    return ""


def _compass(bearing: float | None) -> str:
    if bearing is None:
        return _COMPASS[0]
    return _COMPASS[int(((bearing % 360.0) + 22.5) // 45.0) % 8]


def _bearing(lat0: float, lon0: float, lat1: float, lon1: float) -> float:
    phi0, phi1 = math.radians(lat0), math.radians(lat1)
    d_lon = math.radians(lon1 - lon0)
    y = math.sin(d_lon) * math.cos(phi1)
    x = math.cos(phi0) * math.sin(phi1) - math.sin(phi0) * math.cos(phi1) * math.cos(d_lon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _lat_lon(raw: object) -> list[float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    lon, lat = _float(raw[0]), _float(raw[1])
    if lon is None or lat is None:
        return None
    return [round(lat, 6), round(lon, 6)]


def _float(raw: object) -> float | None:
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _int(raw: object) -> int | None:
    value = _float(raw)
    return int(value) if value is not None and value > 0 else None
