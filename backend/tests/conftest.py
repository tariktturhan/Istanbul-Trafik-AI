from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.services.routing_service import clear_osrm_cache


@pytest.fixture(autouse=True)
def _fresh_route_caches(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test scripts its own OSRM routes; never reuse another test's geometry.

    Background horizon prefetch is off so scripted models see only the calls a
    test makes; tests of the prefetch turn it back on explicitly.
    """
    monkeypatch.setenv("TRAFIK_ROUTE_HORIZON_PREFETCH", "false")
    clear_osrm_cache()
    yield
    clear_osrm_cache()
