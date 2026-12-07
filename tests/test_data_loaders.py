"""Tests for greenhouse data loader, event extractor, and time splits."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from learned_density.data.schemas import Event
from learned_density.data.splits import (
    sequential_split,
    rolling_origin_splits,
    leave_one_out_splits,
)
from learned_density.data.event_extractor import EventExtractor, ExtractionMethod


# ---------------------------------------------------------------------------
# Fixtures: synthetic data files written to tmp_path
# ---------------------------------------------------------------------------


def _write_layout(raw_dir: Path, layout_type: str = "greenhouse_2d") -> None:
    layout = {
        "name": "test_greenhouse",
        "type": layout_type,
        "geometry": {
            "width_meters": 10.0,
            "height_meters": 5.0,
            "num_rows": 4,
            "row_spacing_meters": 1.0,
            "aisle_width_meters": 1.0,
            "row_length_meters": 8.0,
            "row_start_x_meters": 1.0,
            "equipment_stations": [[0.5, 2.5]],
        },
    }
    with (raw_dir / "greenhouse_layout.json").open("w") as f:
        json.dump(layout, f)


def _write_events_csv(exp_dir: Path, n: int = 20, bad: bool = False) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    if bad:
        df = pd.DataFrame({"wrong_col": ["a", "b"]})
    else:
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "event_id": [f"e{i}" for i in range(n)],
                "timestamp": np.arange(n, dtype=float),
                "x_meters": rng.uniform(0.5, 9.5, n),
                "y_meters": rng.uniform(0.5, 4.5, n),
                "event_type": ["growth_anomaly"] * n,
            }
        )
    df.to_csv(exp_dir / "events.csv", index=False)


def _write_metadata(exp_dir: Path) -> None:
    meta = {
        "experiment_id": exp_dir.name,
        "date_start": "2024-01-01",
        "date_end": "2024-01-31",
        "treatment": "LED_full",
        "cultivar": "Butterhead",
    }
    with (exp_dir / "metadata.json").open("w") as f:
        json.dump(meta, f)


@pytest.fixture
def well_formed_raw(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_layout(raw)
    exp1 = raw / "events" / "exp_001"
    exp2 = raw / "events" / "exp_002"
    _write_events_csv(exp1, n=30)
    _write_events_csv(exp2, n=20)
    _write_metadata(exp1)
    _write_metadata(exp2)
    return raw


@pytest.fixture
def malformed_raw(tmp_path):
    raw = tmp_path / "raw_bad"
    raw.mkdir()
    _write_layout(raw)
    bad_exp = raw / "events" / "exp_bad"
    _write_events_csv(bad_exp, bad=True)
    return raw


# ---------------------------------------------------------------------------
# Loader tests
# ---------------------------------------------------------------------------


def test_loader_accepts_well_formed_data(well_formed_raw):
    from learned_density.data.greenhouse_loader import GreenhouseDataset
    ds = GreenhouseDataset(well_formed_raw)
    assert len(ds.experiment_ids) == 2
    evts = ds.events()
    assert len(evts) == 50


def test_loader_rejects_missing_raw_dir(tmp_path):
    from learned_density.data.greenhouse_loader import GreenhouseDataset, GreenhouseDatasetError
    with pytest.raises(GreenhouseDatasetError, match="does not exist"):
        GreenhouseDataset(tmp_path / "nonexistent")


def test_loader_rejects_missing_layout(tmp_path):
    from learned_density.data.greenhouse_loader import GreenhouseDataset, GreenhouseDatasetError
    raw = tmp_path / "raw_no_layout"
    raw.mkdir()
    with pytest.raises(GreenhouseDatasetError, match="greenhouse_layout"):
        GreenhouseDataset(raw)


def test_loader_rejects_bad_schema(malformed_raw):
    from learned_density.data.greenhouse_loader import GreenhouseDataset, GreenhouseDatasetError
    with pytest.raises(GreenhouseDatasetError, match="missing required columns"):
        GreenhouseDataset(malformed_raw)


def test_loader_events_sorted_by_timestamp(well_formed_raw):
    from learned_density.data.greenhouse_loader import GreenhouseDataset
    ds = GreenhouseDataset(well_formed_raw)
    evts = ds.events()
    ts = [e.timestamp for e in evts]
    assert ts == sorted(ts)


def test_loader_filter_by_experiment(well_formed_raw):
    from learned_density.data.greenhouse_loader import GreenhouseDataset
    ds = GreenhouseDataset(well_formed_raw)
    evts = ds.events(experiment_id="exp_001")
    assert len(evts) == 30


def test_loader_sequential_split(well_formed_raw):
    from learned_density.data.greenhouse_loader import GreenhouseDataset
    ds = GreenhouseDataset(well_formed_raw)
    split = ds.sequential_split()
    n_total = len(ds.events())
    n_split = len(split.train.events) + len(split.val.events) + len(split.test.events)
    assert n_split == n_total


# ---------------------------------------------------------------------------
# Split tests
# ---------------------------------------------------------------------------


def _make_events_list(n: int) -> list[Event]:
    return [
        Event(event_id=f"e{i}", timestamp=float(i), x=float(i % 5), y=float(i % 3))
        for i in range(n)
    ]


def test_sequential_split_fractions():
    evts = _make_events_list(100)
    split = sequential_split(evts, train_frac=0.7, val_frac=0.15)
    assert len(split.train.events) == 70
    assert len(split.val.events) == 15
    assert len(split.test.events) == 15


def test_sequential_split_non_overlapping():
    evts = _make_events_list(50)
    split = sequential_split(evts)
    train_ids = {e.event_id for e in split.train.events}
    val_ids = {e.event_id for e in split.val.events}
    test_ids = {e.event_id for e in split.test.events}
    assert len(train_ids & val_ids) == 0
    assert len(val_ids & test_ids) == 0
    assert len(train_ids & test_ids) == 0


def test_rolling_origin_splits_count():
    evts = _make_events_list(100)
    splits = rolling_origin_splits(evts, n_folds=5)
    assert len(splits) == 5


def test_leave_one_out_splits():
    batches = {
        "exp_a": _make_events_list(30),
        "exp_b": _make_events_list(20),
        "exp_c": _make_events_list(25),
    }
    splits = leave_one_out_splits(batches)
    assert len(splits) == 3
    for sp in splits:
        assert len(sp.test.events) in {20, 25, 30}


# ---------------------------------------------------------------------------
# Event extractor tests
# ---------------------------------------------------------------------------


def test_zscore_extractor_detects_spikes():
    rng = np.random.default_rng(0)
    ts = np.arange(200, dtype=float)
    vals = rng.normal(0.0, 1.0, size=200)
    vals[50] = 10.0   # spike
    vals[150] = 10.0  # spike

    extractor = EventExtractor(method=ExtractionMethod.ZSCORE, x_pos=1.0, y_pos=1.0)
    events = extractor.extract(ts, vals)
    spike_times = {e.timestamp for e in events}
    assert 50.0 in spike_times or any(abs(t - 50.0) < 2 for t in spike_times)


def test_quantile_extractor_threshold():
    rng = np.random.default_rng(1)
    ts = np.arange(100, dtype=float)
    vals = rng.uniform(0.0, 10.0, size=100)
    extractor = EventExtractor(
        method=ExtractionMethod.QUANTILE, x_pos=0.0, y_pos=0.0
    )
    from learned_density.data.event_extractor import QuantileConfig
    extractor.config = QuantileConfig(alpha=0.05)
    events = extractor.extract(ts, vals)
    # Expect ~5 % of 100 points = ~5 events
    assert 1 <= len(events) <= 15
