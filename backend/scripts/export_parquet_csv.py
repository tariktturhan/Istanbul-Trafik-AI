"""Export registry ``*.parquet`` tables to sibling ``*.csv`` files for App Control-safe serving.

Uses duckdb when pandas/pyarrow cannot open parquet (Windows Application Control).

    python scripts/export_parquet_csv.py
    python scripts/export_parquet_csv.py path/to/file.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "models" / "xgb_v003_traffic_only" / "cell_encoding.parquet"


def _load(parquet: Path):
    errors: list[str] = []
    try:
        import duckdb

        return duckdb.connect().execute(f"SELECT * FROM read_parquet('{parquet.as_posix()}')").df()
    except Exception as exc:  # noqa: BLE001
        errors.append(f"duckdb: {exc}")
    try:
        import pandas as pd

        return pd.read_parquet(parquet)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pandas: {exc}")
    raise SystemExit("Cannot read parquet:\n" + "\n".join(errors))


def export(parquet: Path) -> Path:
    csv_path = parquet.with_suffix(".csv")
    frame = _load(parquet)
    frame.to_csv(csv_path, index=False)
    print(f"{parquet.name} → {csv_path.name} ({len(frame)} rows, {list(frame.columns)})")
    return csv_path


def main(argv: list[str]) -> None:
    targets = [Path(a) for a in argv] if argv else [DEFAULT]
    for path in targets:
        if not path.is_file():
            raise SystemExit(f"missing: {path}")
        export(path)


if __name__ == "__main__":
    main(sys.argv[1:])
