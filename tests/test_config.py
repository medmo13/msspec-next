"""Unit tests for frozen config dataclasses."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from msspec.config import MuffinTinConfig, PEDConfig, TMatrixConfig


def test_config_immutability_and_canonical_dict() -> None:
    cfg = PEDConfig(level="2p", kinetic_energy_ev=1199.32)
    with pytest.raises(FrozenInstanceError):
        cfg.kinetic_energy_ev = 500.0  # type: ignore[misc]
    d = cfg.to_canonical_dict()
    assert d["level"] == "2p"
    assert d["muffin_tin"]["interstitial_potential_ev"] == 0.0
    assert d["solver"]["algorithm"] == "MI"


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        PEDConfig(level="2p", kinetic_energy_ev=-10.0)
    with pytest.raises(ValueError):
        TMatrixConfig(lmax_mode="imposed", lmaxt=None)
    with pytest.raises(ValueError):
        MuffinTinConfig(hydrogen_radius_ang=0.0)
