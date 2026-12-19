"""Komut satırı (paket kökünden):

    python -m traffic_inference --geohash sxk8zb sxkb8x --issue-time "2024-11-12 18:05" --history-csv fixtures/history_demo_20241112.csv
    python -m traffic_inference --geohash sxk8zb --reference-time "2024-11-12 17:00" --horizons 1 3 --history-csv my_history.csv
    python -m traffic_inference --geohash sxk8zb --issue-time "..." --history-parquet D:/data/traffic_parquet

Çıktı: JSON (her geohash × ufuk için bir kayıt). Çıkış kodu: 0 hepsi ok, 1 en az bir kayıt hatalı, 2 girdi/bütünlük hatası.
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from traffic_inference.predictor import CONFIG, DataFrameHistory, FutureDataAccessError, IntegrityError, ParquetHistory, TrafficPredictor


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geohash", nargs="+", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--issue-time")
    g.add_argument("--reference-time")
    ap.add_argument("--horizons", type=int, nargs="+")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--history-csv")
    src.add_argument("--history-parquet")
    ap.add_argument("--max-time", default=CONFIG.get("demo_max_time"),
                    help="geçmiş verisinin üst sınırı (varsayılan demo sınırı; 'none' ile kapatılır)")
    ap.add_argument("--holiday-policy", choices=["warn", "error"])
    a = ap.parse_args(argv)
    mt = None if str(a.max_time).lower() == "none" else a.max_time
    try:
        hist = DataFrameHistory(pd.read_csv(a.history_csv), max_time=mt) if a.history_csv else ParquetHistory(a.history_parquet, max_time=mt)
        p = TrafficPredictor(history=hist, holiday_policy=a.holiday_policy)
        res = p.predict(a.geohash, issue_time=a.issue_time, reference_time=a.reference_time, horizons=a.horizons)
    except (IntegrityError, ValueError, FutureDataAccessError) as e:
        print(json.dumps({"status": "error", "error_type": type(e).__name__, "error": str(e)}, ensure_ascii=False))
        return 2
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return 0 if all(r["status"].startswith("ok") for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
