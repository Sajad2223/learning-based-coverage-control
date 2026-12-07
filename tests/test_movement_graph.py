"""Tests for graph-based robot movement."""
from __future__ import annotations

import numpy as np
import pytest

from learned_density.agents.agent import Agent, AgentConfig
from learned_density.environments.builder import build_simple_rect
from learned_density.environments.movement_graph import (
    build_movement_graph,
    graph_shortest_path,
    nearest_node,
)


@pytest.fixture
def env():
    return build_simple_rect("test_graph", 4.0, 4.0, grid_resolution=1.0)


@pytest.fixture
def graph(env):
    return build_movement_graph(env)


# ---------------------------------------------------------------------------
# Graph structure tests
# ---------------------------------------------------------------------------

def test_graph_has_nodes(graph, env):
    grid = env.grid_points()
    assert graph.number_of_nodes() == len(grid)


def test_all_nodes_have_pos(graph):
    for _, data in graph.nodes(data=True):
        assert "pos" in data
        assert len(data["pos"]) == 2


def test_edges_have_weight(graph):
    for u, v, data in graph.edges(data=True):
        assert "weight" in data
        assert data["weight"] > 0


def test_8_connectivity(graph, env):
    """Interior nodes should have up to 8 neighbours."""
    grid = env.grid_points()
    # Find an interior node (not on boundary)
    bb = env.bounding_box()
    x_min, y_min, x_max, y_max = bb
    interior_nodes = [
        i for i, (_, data) in enumerate(graph.nodes(data=True))
        if (x_min + 0.5 < data["pos"][0] < x_max - 0.5
            and y_min + 0.5 < data["pos"][1] < y_max - 0.5)
    ]
    if interior_nodes:
        n = interior_nodes[0]
        assert graph.degree(n) >= 3  # at minimum 3 neighbours


def test_graph_connected(graph):
    """All nodes must be reachable from node 0 in a simple rectangle."""
    import networkx as nx
    assert nx.is_connected(graph)


def test_edge_weights_are_euclidean(graph):
    for u, v, data in graph.edges(data=True):
        pos_u = np.array(graph.nodes[u]["pos"])
        pos_v = np.array(graph.nodes[v]["pos"])
        expected = float(np.linalg.norm(pos_u - pos_v))
        assert abs(data["weight"] - expected) < 1e-9


# ---------------------------------------------------------------------------
# nearest_node tests
# ---------------------------------------------------------------------------

def test_nearest_node_exact(graph, env):
    grid = env.grid_points()
    for i, pos in enumerate(grid):
        assert nearest_node(graph, pos) == i


def test_nearest_node_off_grid(graph, env):
    grid = env.grid_points()
    # Slightly perturbed position should still map to correct node
    node = nearest_node(graph, grid[0] + np.array([0.1, 0.1]))
    assert node == 0


# ---------------------------------------------------------------------------
# Shortest path tests
# ---------------------------------------------------------------------------

def test_path_self(graph):
    path = graph_shortest_path(graph, 0, 0)
    assert path == [0]


def test_path_to_neighbour(graph):
    # Any direct neighbour should give a 2-node path
    nbrs = list(graph.neighbors(0))
    assert len(nbrs) > 0
    path = graph_shortest_path(graph, 0, nbrs[0])
    assert path[0] == 0
    assert path[-1] == nbrs[0]
    assert len(path) == 2


def test_path_connects_corners(graph, env):
    grid = env.grid_points()
    bb = env.bounding_box()
    x_min, y_min, x_max, y_max = bb

    def corner(x, y):
        return nearest_node(graph, np.array([x, y]))

    src = corner(x_min, y_min)
    tgt = corner(x_max, y_max)
    path = graph_shortest_path(graph, src, tgt)
    assert path[0] == src
    assert path[-1] == tgt
    assert len(path) >= 2


# ---------------------------------------------------------------------------
# Agent graph movement tests
# ---------------------------------------------------------------------------

def test_snap_to_graph(graph, env):
    cfg = AgentConfig(agent_id=0, initial_position=[0.5, 0.5])
    agent = Agent(cfg, dt=1.0)
    agent.snap_to_graph(graph)
    assert agent.node_idx is not None
    # Position should be exactly a graph node coordinate
    node_pos = np.array(graph.nodes[agent.node_idx]["pos"])
    assert np.allclose(agent.position, node_pos)


def test_advance_on_graph_one_hop(graph, env):
    grid = env.grid_points()
    cfg = AgentConfig(agent_id=0, initial_position=grid[0].tolist(), v_max=2.0)
    agent = Agent(cfg, dt=1.0)
    agent.snap_to_graph(graph)

    tgt_node = list(graph.neighbors(agent.node_idx))[0]
    path = graph_shortest_path(graph, agent.node_idx, tgt_node)
    agent.advance_on_graph(graph, path, max_hops=1)

    assert agent.node_idx == tgt_node
    expected_pos = np.array(graph.nodes[tgt_node]["pos"])
    assert np.allclose(agent.position, expected_pos)


def test_advance_on_graph_multi_hop(graph, env):
    grid = env.grid_points()
    cfg = AgentConfig(agent_id=0, initial_position=grid[0].tolist(), v_max=5.0)
    agent = Agent(cfg, dt=1.0)
    agent.snap_to_graph(graph)

    # Pick a distant target
    src = agent.node_idx
    tgt = len(grid) - 1
    path = graph_shortest_path(graph, src, tgt)
    assert len(path) >= 2

    agent.advance_on_graph(graph, path, max_hops=len(path))
    assert agent.node_idx == tgt


def test_position_always_on_node(graph, env):
    """After any number of steps, agent position must match its node_idx coords."""
    grid = env.grid_points()
    cfg = AgentConfig(agent_id=0, initial_position=grid[0].tolist(), v_max=2.0)
    agent = Agent(cfg, dt=1.0)
    agent.snap_to_graph(graph)

    for tgt_node in range(min(5, len(grid))):
        path = graph_shortest_path(graph, agent.node_idx, tgt_node)
        agent.advance_on_graph(graph, path, max_hops=1)
        node_pos = np.array(graph.nodes[agent.node_idx]["pos"])
        assert np.allclose(agent.position, node_pos), (
            f"Position {agent.position} does not match node {agent.node_idx} pos {node_pos}"
        )
