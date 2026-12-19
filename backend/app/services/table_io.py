"""Read tabular artifacts with a CSV-first fallback when parquet engines are blocked.

Windows Application Control can refuse ``pyarrow`` / ``fastparquet`` native DLLs.
Presentation registries ship a sibling ``.csv`` next to each ``.parquet`` so serving
still works. Prefer CSV when present; otherwise try parquet and surface a clear error.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def sibling_csv(path: Path) -> Path:
    return path.with_suffix(".csv") if path.suffix.lower() == ".parquet" else path


def resolve_table_path(path: Path | str) -> Path:
    """Prefer ``*.csv`` beside a ``*.parquet`` path when the CSV exists."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        csv_path = sibling_csv(path)
        if csv_path.is_file():
            return csv_path
        return path
    if path.suffix.lower() == ".csv" and path.is_file():
        return path
    parquet = path.with_suffix(".parquet") if path.suffix else Path(f"{path}.parquet")
    csv_path = parquet.with_suffix(".csv")
    if csv_path.is_file():
        return csv_path
    if parquet.is_file():
        return parquet
    return path


def read_table(path: Path | str, *, columns: list[str] | None = None) -> pd.DataFrame:
    """Load a frame from CSV (preferred) or parquet.

    ``path`` may point at either extension; if it ends in ``.parquet`` and a
    sibling ``.csv`` exists, the CSV is read instead.
    """
    path = Path(path)
    errors: list[str] = []

    ordered: list[Path] = []
    if path.suffix.lower() == ".parquet":
        csv_path = sibling_csv(path)
        if csv_path.is_file():
            ordered.append(csv_path)
        if path.is_file():
            ordered.append(path)
    elif path.suffix.lower() == ".csv":
        if path.is_file():
            ordered.append(path)
        parquet = path.with_suffix(".parquet")
        if parquet.is_file():
            ordered.append(parquet)
    else:
        resolved = resolve_table_path(path)
        if resolved.is_file():
            ordered.append(resolved)

    # De-duplicate while preserving order.
    seen: set[Path] = set()
    candidates = []
    for candidate in ordered:
        key = candidate.resolve() if candidate.exists() else candidate
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)

    for candidate in candidates:
        try:
            if candidate.suffix.lower() == ".csv":
                frame = pd.read_csv(candidate, usecols=columns)
            else:
                frame = pd.read_parquet(candidate, columns=columns)
            if candidate.suffix.lower() == ".csv" and path.suffix.lower() == ".parquet":
                logger.info("Loaded %s via CSV fallback (%s)", path.name, candidate.name)
            return frame
        except Exception as exc:  # noqa: BLE001 — try next candidate
            errors.append(f"{candidate.name}: {type(exc).__name__}: {exc}")
            logger.warning("Failed reading %s: %s", candidate, exc)

    detail = "; ".join(errors) if errors else f"{path} not found"
    raise ImportError(
        f"Could not read table {path} (CSV/parquet). "
        f"If Windows App Control blocks pyarrow, ensure a sibling .csv exists. ({detail})"
    )


def export_parquet_to_csv(parquet_path: Path | str, csv_path: Path | str | None = None) -> Path:
    """Write ``parquet_path`` to a sibling (or given) CSV. Needs a working parquet engine once."""
    parquet_path = Path(parquet_path)
    csv_path = Path(csv_path) if csv_path is not None else sibling_csv(parquet_path)
    frame = pd.read_parquet(parquet_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    return csv_path
