"""Heterogeneous agent dataclass for coverage-control experiments.

Each agent has:
* A unique integer ID.
* A 2D position evolving under first-order dynamics.
* A configurable maximum speed.
* A charging station location.
* A linear battery model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from .battery import LinearBattery
from .dynamics import FirstOrderDynamics

if TYPE_CHECKING:
    pass


@dataclass
class AgentConfig:
    """Per-agent configuration loaded from YAML.

    Parameters
    ----------
    agent_id : int
    v_max : float
        Maximum speed (m/s).
    initial_position : [x, y]
    charging_station : [x, y]
    battery_capacity_wh : float
    battery_initial_charge : float
        In [0, 1].
    discharge_power_w : float
    charge_power_w : float
    """

    agent_id: int = 0
    v_max: float = 1.0
    initial_position: list[float] = field(default_factory=lambda: [0.0, 0.0])
    charging_station: list[float] = field(default_factory=lambda: [0.0, 0.0])
    battery_capacity_wh: float = 100.0
    battery_initial_charge: float = 1.0
    discharge_power_w: float = 10.0
    charge_power_w: float = 50.0


class Agent:
    """A single heterogeneous agent in the coverage environment.

    Parameters
    ----------
    cfg : AgentConfig
    dt : float
        Simulation time step (s).
    """

    def __init__(self, cfg: AgentConfig, dt: float = 0.1) -> None:
        self.agent_id = cfg.agent_id
        self.v_max = cfg.v_max
        self.dt = dt
        self._position: NDArray[np.float64] = np.array(
            cfg.initial_position, dtype=np.float64
        )
        self.charging_station: NDArray[np.float64] = np.array(
            cfg.charging_station, dtype=np.float64
        )
        self.battery = LinearBattery(
            capacity_wh=cfg.battery_capacity_wh,
            initial_charge=cfg.battery_initial_charge,
            discharge_power_w=cfg.discharge_power_w,
            charge_power_w=cfg.charge_power_w,
        )
        self._dynamics = FirstOrderDynamics(v_max=cfg.v_max, dt=dt)
        # Geodesic waypoints queued for the current step (free-space movement)
        self._waypoints: list[NDArray[np.float64]] = []
        # Graph-based movement: current node index (None until snapped)
        self.node_idx: int | None = None

    @property
    def position(self) -> NDArray[np.float64]:
        return self._position.copy()

    def set_position(self, pos: NDArray[np.float64]) -> None:
        self._position = np.asarray(pos, dtype=np.float64).ravel()[:2]
        self.node_idx = None  # position no longer guaranteed to be on a node

    def snap_to_graph(self, graph: nx.Graph) -> None:
        """Snap agent position to the nearest graph node.

        After calling this, ``node_idx`` is set and ``position`` returns
        the exact coordinates of that node.  Must be called before
        :meth:`advance_on_graph`.

        Parameters
        ----------
        graph : nx.Graph  from :meth:`Environment.movement_graph`
        """
        from learned_density.environments.movement_graph import nearest_node
        self.node_idx = nearest_node(graph, self._position)
        self._position = np.array(
            graph.nodes[self.node_idx]["pos"], dtype=np.float64
        )

    def advance_on_graph(
        self,
        graph: nx.Graph,
        path: list[int],
        max_hops: int = 1,
    ) -> None:
        """Move along ``path`` by at most ``max_hops`` edges.

        The agent always lands on a node.  Battery is discharged once per hop.

        Parameters
        ----------
        graph : nx.Graph
        path : list of node indices from current node to target (inclusive)
        max_hops : int  maximum edges to traverse this step
        """
        if not path or len(path) < 2:
            return
        assert self.node_idx is not None, "Call snap_to_graph before advance_on_graph"
        # path[0] should be the current node; skip it
        steps = path[1: max_hops + 1]
        for node in steps:
            self._position = np.array(graph.nodes[node]["pos"], dtype=np.float64)
            self.node_idx = node
            self.battery.step(moving=True, dt_s=self.dt)

    def step_toward(self, target: NDArray[np.float64]) -> None:
        """Move one step toward ``target`` using first-order dynamics.

        Updates position and depletes the battery.

        Parameters
        ----------
        target : shape-(2,) destination
        """
        new_pos = self._dynamics.step_toward(self._position, np.asarray(target, dtype=np.float64))
        moved = bool(not np.allclose(new_pos, self._position, atol=1e-9))
        self._position = new_pos
        self.battery.step(moving=moved, dt_s=self.dt)

    def step_along_path(self, waypoints: list[NDArray[np.float64]]) -> None:
        """Advance along a geodesic waypoint list.

        Parameters
        ----------
        waypoints : ordered list of shape-(2,) points leading to the target
        """
        new_pos, remaining = self._dynamics.step_along_path(self._position, waypoints)
        moved = bool(not np.allclose(new_pos, self._position, atol=1e-9))
        self._position = new_pos
        self._waypoints = remaining
        self.battery.step(moving=moved, dt_s=self.dt)

    def distance_to(self, other: NDArray[np.float64]) -> float:
        """Euclidean distance to another point."""
        return float(np.linalg.norm(self._position - np.asarray(other)))

    def state_dict(self) -> dict[str, Any]:
        """Return a serialisable snapshot of the agent state."""
        return {
            "agent_id": self.agent_id,
            "position": self._position.tolist(),
            "battery_charge": self.battery.charge,
        }

    def reset(self, cfg: AgentConfig) -> None:
        """Reset agent to the initial state defined in ``cfg``."""
        self._position = np.array(cfg.initial_position, dtype=np.float64)
        self.battery._charge = float(cfg.battery_initial_charge)
        self._waypoints = []

    @classmethod
    def default_fleet(
        cls,
        n: int,
        positions: list[list[float]],
        v_maxes: list[float] | None = None,
        dt: float = 0.1,
    ) -> list[Agent]:
        """Create a fleet of ``n`` agents with given positions.

        Parameters
        ----------
        n : int
        positions : list of [x, y]
        v_maxes : optional per-agent max speeds (default 1.0 m/s)
        dt : float

        Returns
        -------
        list of Agent
        """
        if v_maxes is None:
            v_maxes = [1.0] * n
        return [
            cls(
                AgentConfig(
                    agent_id=i,
                    v_max=float(v_maxes[i]),
                    initial_position=positions[i],
                    charging_station=positions[i],
                ),
                dt=dt,
            )
            for i in range(n)
        ]
