"""Participant label corrections for sessions recorded under the wrong subject name."""

from __future__ import annotations

import json
from functools import lru_cache

from ..paths import CONFIG

OVERRIDES = CONFIG / "participant_overrides.json"


@lru_cache(maxsize=1)
def _overrides() -> dict[str, dict]:
    if not OVERRIDES.is_file():
        return {}
    return json.loads(OVERRIDES.read_text()).get("sessions", {})


def override_for(session: str) -> dict | None:
    """Correction for ``[EgoMotionActions/]<date>/<primitive>/<session>``: {"participant", "labelled_as", "reason"}."""
    return _overrides().get(session.removeprefix("EgoMotionActions/"))


BODY1_PAIRS = OVERRIDES.with_name("body1_pairs.json")


@lru_cache(maxsize=1)
def _body1_pairs() -> dict[str, dict]:
    if not BODY1_PAIRS.is_file():
        return {}
    return json.loads(BODY1_PAIRS.read_text()).get("dates", {})


def body1_for(session: str, body0: str | None) -> dict | None:
    """Second person of an HH take: the partner of ``body0`` in that date's pair, {"participant", "reason"}."""
    e = _body1_pairs().get(session.removeprefix("EgoMotionActions/").split("/")[0])
    if not e or not body0 or body0.lower() not in e["pair"]:
        return None
    return {"participant": next(p for p in e["pair"] if p != body0.lower()), "reason": e["reason"]}
