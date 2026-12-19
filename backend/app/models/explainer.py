"""TreeSHAP explanations formatted for the mobile UI.

SHAP values are additive (``base_value + Σ φ_i = prediction``), so related raw
features (e.g. ``hour``, ``hour_sin``, ``hour_cos``) can be summed into a
single human-readable factor without breaking the decomposition.

Output schema (:class:`ExplanationResponse`)::

    {
      "base_value": 32.5,
      "prediction": 24.1,
      "factors": [{"feature": "Yoğun Saat", "impact": -8.1, "direction": "decrease"}, ...],
      "summary": "Son bir saatte hız belirgin şekilde düştü. Ayrıca yoğun saat ve yağış miktarı etkili oldu."
    }
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import xgboost as xgb
from pydantic import BaseModel, Field

from app.models.tabular_models import RandomForestTrafficModel, XGBoostTrafficModel

logger = logging.getLogger(__name__)

Language = Literal["tr", "en"]
Direction = Literal["increase", "decrease"]
TreeModel = RandomForestTrafficModel | XGBoostTrafficModel
# shap pulls scikit-learn at import time; keep it lazy so App Control DLL blocks
# do not prevent XGBoost / handover serving from starting.


# ---------------------------------------------------------------------- #
# Response schema
# ---------------------------------------------------------------------- #
class FactorContribution(BaseModel):
    """One UI factor: aggregated SHAP contribution in km/h."""

    feature: str
    impact: float
    direction: Direction


class ExplanationResponse(BaseModel):
    """Local explanation payload consumed by the mobile client."""

    base_value: float = Field(description="Model expected value (km/h).")
    prediction: float = Field(description="Predicted t+1 average speed (km/h).")
    factors: list[FactorContribution]
    summary: str


# ---------------------------------------------------------------------- #
# Feature → UI label mapping
# ---------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FeatureDescriptor:
    """Semantic group key (drives summary sentences) and display label."""

    group: str
    label: str


GROUP_LABELS: Final[Mapping[str, Mapping[Language, str]]] = {
    "rush_hour": {"tr": "Yoğun Saat", "en": "Rush Hour"},
    "time_of_day": {"tr": "Günün Saati", "en": "Time of Day"},
    "day_of_week": {"tr": "Haftanın Günü", "en": "Day of Week"},
    "season": {"tr": "Mevsim", "en": "Season"},
    "weekend": {"tr": "Hafta Sonu", "en": "Weekend"},
    "holiday": {"tr": "Resmi Tatil", "en": "Public Holiday"},
    "last_hour_speed": {"tr": "Son 1 Saat Hız", "en": "Last Hour Speed"},
    "recent_speed": {"tr": "Yakın Geçmiş Hız", "en": "Recent Speed Trend"},
    "daily_pattern": {"tr": "Dünkü Aynı Saat Hız", "en": "Same Hour Yesterday"},
    "weekly_pattern": {"tr": "Geçen Hafta Aynı Saat Hız", "en": "Same Hour Last Week"},
    "speed_volatility": {"tr": "Hız Dalgalanması", "en": "Speed Volatility"},
    "vehicle_volume": {"tr": "Araç Yoğunluğu", "en": "Vehicle Volume"},
    "temperature": {"tr": "Sıcaklık", "en": "Temperature"},
    "precipitation": {"tr": "Yağış Miktarı", "en": "Precipitation"},
    "rain_at_rush_hour": {"tr": "Yoğun Saatte Yağış", "en": "Rain at Rush Hour"},
    "wind": {"tr": "Rüzgar Hızı", "en": "Wind Speed"},
    "weather_condition": {"tr": "Hava Durumu", "en": "Weather Condition"},
    "parking": {"tr": "Otopark Doluluğu", "en": "Parking Occupancy"},
    "data_coverage": {"tr": "Veri Kapsamı", "en": "Data Coverage"},
    "location_profile": {"tr": "Konum Profili", "en": "Location Profile"},
}

GROUP_RULES: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(pattern), group)
    for pattern, group in (
        (r"^is_rush_hour$", "rush_hour"),
        (r"^(hour|hour_sin|hour_cos)$", "time_of_day"),
        (r"^(day_of_week|dayofweek|dow_sin|dow_cos)$", "day_of_week"),
        (r"^(month|month_sin|month_cos)$", "season"),
        (r"^is_weekend$", "weekend"),
        (r"^(is_holiday|is_public_holiday|is_holiday_eve)$", "holiday"),
        (r"^(avg_speed|speed_t)$", "last_hour_speed"),
        (r"^((avg_speed|speed)_(lag|roll_mean)_24h|speed_target_daily_lag)$", "daily_pattern"),
        (r"^((avg_speed|speed)_lag_168h|speed_target_weekly_lag)$", "weekly_pattern"),
        (r"^((avg_speed|speed)_(lag|roll_mean)_\d+h|speed_diff_1h)$", "recent_speed"),
        (r"^((avg_speed|speed)_roll_std_\d+h|speed_roll_(min|max)_\d+h|speed_range|min_speed|max_speed)$",
         "speed_volatility"),
        (r"^(vehicle_count|vehicles_)", "vehicle_volume"),
        (r"^obs_count_", "data_coverage"),
        (r"^cell_", "location_profile"),
        (r"^weather_temperature", "temperature"),
        (r"^weather_rain_x_peak$", "rain_at_rush_hour"),
        (r"^weather_(precipitation|rain|is_precipitating|is_raining)", "precipitation"),
        (r"^weather_wind_speed", "wind"),
        (r"^weather_weather_code", "weather_condition"),
        (r"^parking_", "parking"),
    )
)

_LAG_RE: Final = re.compile(r"^(avg_speed|vehicle_count)_lag_(\d+)h$")
_ROLL_RE: Final = re.compile(r"^(avg_speed|vehicle_count)_roll_(mean|std)_(\d+)h$")
_LEAD_RE: Final = re.compile(r"^(weather_.+)_lead_(\d+)h$")

_DETAIL_TEMPLATES: Final[Mapping[tuple[str, str], Mapping[Language, str]]] = {
    ("avg_speed", "lag"): {"tr": "{n} Saat Önceki Hız", "en": "Speed {n}h Ago"},
    ("vehicle_count", "lag"): {"tr": "{n} Saat Önceki Araç Sayısı", "en": "Vehicle Count {n}h Ago"},
    ("avg_speed", "mean"): {"tr": "Son {n} Saat Ort. Hız", "en": "{n}h Avg Speed"},
    ("vehicle_count", "mean"): {"tr": "Son {n} Saat Ort. Araç Sayısı", "en": "{n}h Avg Vehicle Count"},
    ("avg_speed", "std"): {"tr": "Son {n} Saat Hız Dalgalanması", "en": "{n}h Speed Volatility"},
    ("vehicle_count", "std"): {
        "tr": "Son {n} Saat Araç Sayısı Dalgalanması",
        "en": "{n}h Vehicle Count Volatility",
    },
}
_FORECAST_SUFFIX: Final[Mapping[Language, str]] = {"tr": " (Tahmin)", "en": " (Forecast)"}


def describe_feature(name: str, *, language: Language = "tr", grouped: bool = True) -> FeatureDescriptor:
    """Map a raw feature name to its semantic group and UI label.

    With ``grouped=True`` related features share one coarse label (e.g. all
    precipitation variants → "Yağış Miktarı"); otherwise lag/rolling/forecast
    features receive specific labels such as "3 Saat Önceki Hız".
    Unknown features fall back to their raw name.
    """
    group = next((g for pattern, g in GROUP_RULES if pattern.match(name)), "other")
    base_label = GROUP_LABELS[group][language] if group in GROUP_LABELS else name
    if grouped:
        return FeatureDescriptor(group=group, label=base_label)

    if match := _LAG_RE.match(name):
        template = _DETAIL_TEMPLATES[(match.group(1), "lag")][language]
        return FeatureDescriptor(group=group, label=template.format(n=match.group(2)))
    if match := _ROLL_RE.match(name):
        template = _DETAIL_TEMPLATES[(match.group(1), match.group(2))][language]
        return FeatureDescriptor(group=group, label=template.format(n=match.group(3)))
    if _LEAD_RE.match(name):
        return FeatureDescriptor(group=group, label=base_label + _FORECAST_SUFFIX[language])
    return FeatureDescriptor(group=group, label=base_label)


# ---------------------------------------------------------------------- #
# Summary sentences
# ---------------------------------------------------------------------- #
_LEAD_SENTENCES: Final[Mapping[str, Mapping[Direction, Mapping[Language, str]]]] = {
    "last_hour_speed": {
        "decrease": {
            "tr": "Son bir saatte hız belirgin şekilde düştü.",
            "en": "Speed dropped noticeably over the last hour.",
        },
        "increase": {
            "tr": "Son bir saatteki hız akışın rahat olduğunu gösteriyor.",
            "en": "Last-hour speed indicates free-flowing traffic.",
        },
    },
    "recent_speed": {
        "decrease": {
            "tr": "Son birkaç saatte hız düşüş eğiliminde.",
            "en": "Speed has been trending down over the last few hours.",
        },
        "increase": {
            "tr": "Son birkaç saatte hız artış eğiliminde.",
            "en": "Speed has been trending up over the last few hours.",
        },
    },
    "rush_hour": {
        "decrease": {
            "tr": "Yoğun saat dilimi trafiği yavaşlatıyor.",
            "en": "Rush hour is slowing traffic down.",
        },
        "increase": {
            "tr": "Yoğun saat dışında olunması akışı rahatlatıyor.",
            "en": "Being outside rush hour eases the flow.",
        },
    },
    "precipitation": {
        "decrease": {"tr": "Yağış trafiği yavaşlatıyor.", "en": "Precipitation is slowing traffic."},
        "increase": {"tr": "Kuru hava akışı destekliyor.", "en": "Dry weather supports the flow."},
    },
    "temperature": {
        "decrease": {
            "tr": "Sıcaklık koşulları hızı olumsuz etkiliyor.",
            "en": "Temperature conditions are lowering speed.",
        },
        "increase": {
            "tr": "Sıcaklık koşulları akışı destekliyor.",
            "en": "Temperature conditions support the flow.",
        },
    },
    "daily_pattern": {
        "decrease": {
            "tr": "Dün aynı saatte de trafik yavaştı.",
            "en": "Traffic was also slow at this hour yesterday.",
        },
        "increase": {
            "tr": "Dün aynı saatte trafik akıcıydı.",
            "en": "Traffic flowed well at this hour yesterday.",
        },
    },
    "weekly_pattern": {
        "decrease": {
            "tr": "Geçen hafta aynı saatte de trafik yavaştı.",
            "en": "Traffic was also slow at this hour last week.",
        },
        "increase": {
            "tr": "Geçen hafta aynı saatte trafik akıcıydı.",
            "en": "Traffic flowed well at this hour last week.",
        },
    },
}
_GENERIC_LEAD: Final[Mapping[Language, Mapping[Direction, str]]] = {
    "tr": {"decrease": "{label} tahmini hızı düşürüyor.", "increase": "{label} tahmini hızı artırıyor."},
    "en": {
        "decrease": "{label} is lowering the predicted speed.",
        "increase": "{label} is raising the predicted speed.",
    },
}
_NO_FACTOR: Final[Mapping[Language, str]] = {
    "tr": "Belirgin bir etken bulunamadı; tahmin ortalamaya yakın.",
    "en": "No dominant factor; the prediction is close to the average.",
}


def _turkish_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def _join(items: list[str], conjunction: str) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {conjunction} {items[-1]}"


# ---------------------------------------------------------------------- #
# Explainer
# ---------------------------------------------------------------------- #
class ContributionFormatter:
    """Turns one row of additive feature contributions into the UI payload.

    Model-agnostic: used by :class:`TrafficXAIExplainer` and by models that
    compute their own TreeSHAP values (e.g. the frozen handover booster).

    Args:
        feature_names: Feature order of the contribution vectors.
        language: UI language, ``"tr"`` or ``"en"``.
        top_k: Maximum number of factors returned per explanation.
        min_abs_impact: Factors with ``|impact|`` (km/h) below this are dropped.
        group_features: Merge related raw features into coarse UI factors.
        decimals: Rounding applied to numbers in the payload.
        additivity_tolerance: Warn if ``base + Σφ`` deviates from the model
            prediction by more than this many km/h.
    """

    def __init__(
        self,
        feature_names: list[str],
        *,
        language: Language = "tr",
        top_k: int = 4,
        min_abs_impact: float = 0.05,
        group_features: bool = True,
        decimals: int = 2,
        additivity_tolerance: float = 0.5,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.language: Language = language
        self.top_k = top_k
        self.min_abs_impact = min_abs_impact
        self.group_features = group_features
        self.decimals = decimals
        self.additivity_tolerance = additivity_tolerance
        self.feature_names: list[str] = list(feature_names)
        self._descriptors = [
            describe_feature(n, language=language, grouped=group_features) for n in self.feature_names
        ]

    def aggregate(self, contributions: npt.ArrayLike) -> list[tuple[FeatureDescriptor, float]]:
        """Sum one row of SHAP values per UI label, sorted by ``|impact|`` descending."""
        row = np.asarray(contributions, dtype=np.float64).ravel()
        totals: dict[str, tuple[FeatureDescriptor, float]] = {}
        for descriptor, value in zip(self._descriptors, row):
            prev = totals.get(descriptor.label)
            totals[descriptor.label] = (descriptor, value + (prev[1] if prev else 0.0))
        return sorted(totals.values(), key=lambda item: abs(item[1]), reverse=True)

    def format(self, contributions: npt.ArrayLike, *, base_value: float, prediction: float) -> ExplanationResponse:
        """UI payload for one row of contributions (feature order = :attr:`feature_names`)."""
        reconstructed = base_value + float(np.nansum(np.asarray(contributions, dtype=np.float64)))
        if abs(reconstructed - prediction) > self.additivity_tolerance:
            logger.warning(
                "SHAP additivity gap %.3f km/h (base+Σφ=%.3f, prediction=%.3f)",
                reconstructed - prediction,
                reconstructed,
                prediction,
            )

        selected = [
            (descriptor, impact)
            for descriptor, impact in self.aggregate(contributions)
            if abs(impact) >= self.min_abs_impact
        ][: self.top_k]
        factors = [
            FactorContribution(
                feature=descriptor.label,
                impact=round(impact, self.decimals),
                direction="increase" if impact > 0 else "decrease",
            )
            for descriptor, impact in selected
        ]
        return ExplanationResponse(
            base_value=round(base_value, self.decimals),
            prediction=round(prediction, self.decimals),
            factors=factors,
            summary=self._summary(selected),
        )

    def _summary(self, selected: list[tuple[FeatureDescriptor, float]]) -> str:
        lang = self.language
        if not selected:
            return _NO_FACTOR[lang]

        top, impact = selected[0]
        direction: Direction = "increase" if impact > 0 else "decrease"
        templates = _LEAD_SENTENCES.get(top.group)
        lead = (
            templates[direction][lang]
            if templates is not None
            else _GENERIC_LEAD[lang][direction].format(label=top.label)
        )

        others = [d.label for d, _ in selected[1:3]]
        if not others:
            return lead
        if lang == "tr":
            return f"{lead} Ayrıca {_join([_turkish_lower(o) for o in others], 've')} etkili oldu."
        joined = _join([others[0], *[o.lower() for o in others[1:]]], "and")
        return f"{lead} {joined} also played a role."


class TrafficXAIExplainer(ContributionFormatter):
    """TreeSHAP explainer for fitted Random Forest / XGBoost traffic models.

    XGBoost models are explained with the booster's native TreeSHAP
    (``pred_contribs=True``): ``shap.TreeExplainer`` re-parses the model and
    drifts from ``predict`` by several hundredths of a km/h on xgboost >= 3,
    whereas the native contributions are additive up to float32 rounding.

    Args:
        model: Fitted :class:`RandomForestTrafficModel` or :class:`XGBoostTrafficModel`.
        language, top_k, min_abs_impact, group_features, decimals,
        additivity_tolerance: See :class:`ContributionFormatter`.
    """

    def __init__(
        self,
        model: TreeModel,
        *,
        language: Language = "tr",
        top_k: int = 4,
        min_abs_impact: float = 0.05,
        group_features: bool = True,
        decimals: int = 2,
        additivity_tolerance: float = 0.5,
    ) -> None:
        if not isinstance(model, (RandomForestTrafficModel, XGBoostTrafficModel)):
            raise TypeError(f"TreeSHAP requires a tree model, got {type(model).__name__}")
        super().__init__(
            list(model.feature_names_),
            language=language,
            top_k=top_k,
            min_abs_impact=min_abs_impact,
            group_features=group_features,
            decimals=decimals,
            additivity_tolerance=additivity_tolerance,
        )
        self.model = model
        self._booster: xgb.Booster | None = None
        self._explainer: Any = None
        if isinstance(model, XGBoostTrafficModel):
            self._booster = model.explainable_estimator
            empty = pd.DataFrame(np.full((1, len(self.feature_names)), np.nan), columns=self.feature_names)
            self.base_value: float = float(self._native_contributions(empty)[0, -1])
        else:
            import shap  # noqa: PLC0415 — optional; RF-only path

            self._explainer = shap.TreeExplainer(model.explainable_estimator)
            self.base_value = float(np.ravel(self._explainer.expected_value)[0])

    # ------------------------------------------------------------------ #
    # Raw SHAP
    # ------------------------------------------------------------------ #
    def shap_values(self, X: pd.DataFrame) -> npt.NDArray[np.float64]:
        """Raw SHAP matrix ``[n_rows, n_features]`` in the model's feature order."""
        frame = self.model.feature_frame(X)
        if self._booster is not None:
            return self._native_contributions(frame)[:, :-1]
        assert self._explainer is not None
        values = np.asarray(self._explainer.shap_values(frame, check_additivity=False), dtype=np.float64)
        if values.ndim == 3:
            values = values[..., 0]
        return values.reshape(len(frame), len(self.feature_names))

    def _native_contributions(self, frame: pd.DataFrame) -> npt.NDArray[np.float64]:
        """``[n_rows, n_features + 1]`` XGBoost TreeSHAP values; the last column is the bias."""
        assert self._booster is not None
        matrix = xgb.DMatrix(frame.astype("float32"), feature_names=self.feature_names)
        contributions = self._booster.predict(matrix, pred_contribs=True)
        return np.asarray(contributions, dtype=np.float64).reshape(len(frame), len(self.feature_names) + 1)

    # ------------------------------------------------------------------ #
    # UI payloads
    # ------------------------------------------------------------------ #
    def explain_instance(self, x: pd.DataFrame | pd.Series) -> ExplanationResponse:
        """Explain a single row (one-row DataFrame or Series of features)."""
        frame = x.to_frame().T if isinstance(x, pd.Series) else x
        if len(frame) != 1:
            raise ValueError(f"explain_instance expects exactly one row, got {len(frame)}")
        return self._build_response(self.shap_values(frame)[0], float(self.model.predict(frame)[0]))

    def explain_batch(self, X: pd.DataFrame) -> list[ExplanationResponse]:
        """Explain each row of ``X``."""
        values = self.shap_values(X)
        predictions = self.model.predict(X)
        return [self._build_response(v, float(p)) for v, p in zip(values, predictions)]

    def global_importance(self, X: pd.DataFrame, *, top_k: int | None = None) -> list[dict[str, float | str]]:
        """Mean ``|SHAP|`` per UI label over ``X`` (aggregation by label before averaging)."""
        values = self.shap_values(X)
        labels = [d.label for d in self._descriptors]
        per_label = pd.DataFrame(values, columns=labels).T.groupby(level=0).sum().T
        importance = per_label.abs().mean().sort_values(ascending=False)
        if top_k is not None:
            importance = importance.head(top_k)
        return [
            {"feature": str(label), "mean_abs_impact": round(float(v), self.decimals)}
            for label, v in importance.items()
        ]

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _build_response(self, contributions: np.ndarray, prediction: float) -> ExplanationResponse:
        return self.format(contributions, base_value=self.base_value, prediction=prediction)
