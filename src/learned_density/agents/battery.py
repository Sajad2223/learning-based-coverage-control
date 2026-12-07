"""Battery models for heterogeneous agents.

Phase 1 uses a simple linear depletion model.  The interface is kept
abstract so that more realistic nonlinear models can be plugged in later.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class BatteryModel(ABC):
    """Abstract battery model.

    Parameters
    ----------
    capacity_wh : float
        Total energy capacity in watt-hours.
    initial_charge : float
        Initial state of charge in [0, 1].
    """

    def __init__(self, capacity_wh: float, initial_charge: float = 1.0) -> None:
        if capacity_wh <= 0:
            raise ValueError(f"capacity_wh must be positive, got {capacity_wh}")
        initial_charge = float(np.clip(initial_charge, 0.0, 1.0))
        self.capacity_wh = capacity_wh
        self._charge: float = initial_charge

    @property
    def charge(self) -> float:
        """Current state of charge in [0, 1]."""
        return self._charge

    @property
    def energy_wh(self) -> float:
        """Current energy in watt-hours."""
        return self._charge * self.capacity_wh

    @abstractmethod
    def deplete(self, power_w: float, dt_s: float) -> None:
        """Deplete the battery by ``power_w`` watts for ``dt_s`` seconds."""

    @abstractmethod
    def charge_battery(self, power_w: float, dt_s: float) -> None:
        """Charge the battery at ``power_w`` watts for ``dt_s`` seconds."""

    @property
    def is_depleted(self) -> bool:
        return self._charge <= 1e-6


import numpy as np  # noqa: E402


class LinearBattery(BatteryModel):
    """Linear battery depletion model.

    Energy decreases linearly with time at a fixed power draw.  Charging
    also proceeds linearly up to the capacity limit.

    Parameters
    ----------
    capacity_wh : float
    initial_charge : float
        State of charge in [0, 1].
    discharge_power_w : float
        Nominal discharge power when moving.
    charge_power_w : float
        Charging power at the charging station.
    """

    def __init__(
        self,
        capacity_wh: float = 100.0,
        initial_charge: float = 1.0,
        discharge_power_w: float = 10.0,
        charge_power_w: float = 50.0,
    ) -> None:
        super().__init__(capacity_wh, initial_charge)
        self.discharge_power_w = discharge_power_w
        self.charge_power_w = charge_power_w

    def deplete(self, power_w: float, dt_s: float) -> None:
        """Deplete by ``power_w`` × ``dt_s`` joules (converted to Wh).

        Parameters
        ----------
        power_w : float  (watts)
        dt_s    : float  (seconds)
        """
        delta_wh = power_w * dt_s / 3600.0
        self._charge = float(np.clip(self._charge - delta_wh / self.capacity_wh, 0.0, 1.0))

    def charge_battery(self, power_w: float, dt_s: float) -> None:
        """Charge by ``power_w`` × ``dt_s`` joules.

        Parameters
        ----------
        power_w : float
        dt_s    : float
        """
        delta_wh = power_w * dt_s / 3600.0
        self._charge = float(np.clip(self._charge + delta_wh / self.capacity_wh, 0.0, 1.0))

    def step(self, moving: bool, dt_s: float) -> None:
        """Convenience: deplete if moving, skip otherwise."""
        if moving:
            self.deplete(self.discharge_power_w, dt_s)
