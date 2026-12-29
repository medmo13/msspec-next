"""Unit tests for binding-energy data and core-level parsing."""

from __future__ import annotations

import pytest

from msspec.data import ELECTRON_BE, XRaySource, guess_kinetic_energy, parse_level


def test_parse_level() -> None:
    assert parse_level("1s") == (1, 0, 0.5, "k")
    assert parse_level("2p3/2") == (2, 1, 1.5, "l3")
    assert parse_level("2p") == (2, 1, 0.5, "l2")
    assert parse_level("4f7/2") == (4, 3, 3.5, "n7")
    with pytest.raises(ValueError):
        parse_level("2d")


def test_guess_kinetic_energy() -> None:
    assert ELECTRON_BE[79]["n7"] == pytest.approx(84.0)
    ke = guess_kinetic_energy("Au", "4f7/2", XRaySource.MG_KALPHA, work_function_ev=4.5)
    assert ke == pytest.approx(1253.6 - 84.0 - 4.5)
    ke_custom_wf = guess_kinetic_energy(79, "4f7/2", XRaySource.AL_KALPHA, work_function_ev=5.0)
    assert ke_custom_wf == pytest.approx(1486.6 - 84.0 - 5.0)
