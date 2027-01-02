"""The pilots' description no longer comes from another repository; it must stay the same."""

from __future__ import annotations

from hashlib import sha256

from experiments.sight_speed_pilot import build_spec


def test_the_description_is_still_that_of_the_study():
    text = repr(build_spec(2.0, 2.0, 0, 360).to_dict())
    assert sha256(text.encode()).hexdigest()[:16] == "ef3c26466fea57b9"
