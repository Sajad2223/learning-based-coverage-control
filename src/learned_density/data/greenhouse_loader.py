"""Greenhouse dataset loader with strict schema validation.

Expected directory layout::

    data/raw/
    ├── greenhouse_layout.{json,yaml}
    ├── events/
    │   └── <experiment_id>/
    │       ├── events.csv
    │       └── metadata.json
    └── environmental/          (optional)
        └── <experiment_id>/
            └── *.csv

The ``events.csv`` must contain these columns:
    event_id, timestamp, x_meters, y_meters
    (optionally: z_meters, event_type, severity, source_sensor, confidence)

Timestamps are expected as ISO-8601 strings **or** floats (seconds since epoch).
The loader aligns all timestamps to a common epoch (earliest event across all
experiments = t=0).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .schemas import Event, EventBatch, ExperimentMetadata, GreenhouseLayoutSchema
from .splits import SplitResult, sequential_split

logger = logging.getLogger(__name__)

# Required columns in events.csv
_REQUIRED_COLS = {"event_id", "timestamp", "x_meters", "y_meters"}
# Optional columns and their defaults
_OPTIONAL_COLS: dict[str, Any] = {
    "z_meters": None,
    "event_type": "unknown",
    "severity": None,
    "source_sensor": None,
    "confidence": None,
}


class GreenhouseDatasetError(ValueError):
    """Raised when the greenhouse data layout or schema is invalid."""


class GreenhouseDataset:
    """Parsed greenhouse dataset with experiment-level accessors.

    Parameters
    ----------
    raw_dir : Path
        Root directory containing ``greenhouse_layout.*`` and ``events/``.

    Raises
    ------
    GreenhouseDatasetError
        If the directory layout or any CSV file violates the expected schema.
    """

    def __init__(self, raw_dir: Path | str) -> None:
        self.raw_dir = Path(raw_dir)
        self._validate_layout()
        self._layout_schema: GreenhouseLayoutSchema = self._load_layout()
        self._metadata: dict[str, ExperimentMetadata] = {}
        self._events: dict[str, list[Event]] = {}
        self._epoch: float = 0.0
        self._load_all_experiments()

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    @property
    def experiment_ids(self) -> list[str]:
        """Return sorted list of experiment IDs."""
        return sorted(self._events.keys())

    @property
    def layout_schema(self) -> GreenhouseLayoutSchema:
        return self._layout_schema

    def events(
        self,
        experiment_id: str | None = None,
        treatment: str | None = None,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> list[Event]:
        """Return events matching the given filters.

        Parameters
        ----------
        experiment_id : str | None  filter by experiment
        treatment : str | None      filter by treatment label
        t_start, t_end : float | None  time window filter

        Returns
        -------
        sorted list of Event
        """
        if experiment_id is not None:
            if experiment_id not in self._events:
                raise KeyError(f"Unknown experiment_id: {experiment_id!r}")
            evts = list(self._events[experiment_id])
        else:
            evts = [e for sublist in self._events.values() for e in sublist]

        if treatment is not None:
            valid_exps = {
                eid
                for eid, m in self._metadata.items()
                if m.treatment == treatment
            }
            evts = [e for e in evts if self._event_exp_id(e) in valid_exps]

        if t_start is not None:
            evts = [e for e in evts if e.timestamp >= t_start]
        if t_end is not None:
            evts = [e for e in evts if e.timestamp <= t_end]

        evts.sort(key=lambda e: e.timestamp)
        return evts

    def as_batch(self, experiment_id: str | None = None) -> EventBatch:
        """Return events as an :class:`~.schemas.EventBatch`.

        Parameters
        ----------
        experiment_id : str | None
        """
        evts = self.events(experiment_id=experiment_id)
        if not evts:
            return EventBatch(events=[], t_start=0.0, t_end=0.0, experiment_id=experiment_id)
        return EventBatch(
            events=evts,
            t_start=evts[0].timestamp,
            t_end=evts[-1].timestamp,
            experiment_id=experiment_id,
        )

    def sequential_split(
        self,
        experiment_id: str | None = None,
        train_frac: float = 0.70,
        val_frac: float = 0.15,
    ) -> SplitResult:
        """Return a sequential train/val/test split.

        Parameters
        ----------
        experiment_id : str | None
        train_frac : float
        val_frac : float
        """
        evts = self.events(experiment_id=experiment_id)
        return sequential_split(evts, train_frac=train_frac, val_frac=val_frac,
                                experiment_id=experiment_id)

    # ------------------------------------------------------------------
    # Private loading helpers
    # ------------------------------------------------------------------

    def _validate_layout(self) -> None:
        if not self.raw_dir.exists():
            raise GreenhouseDatasetError(
                f"raw_dir does not exist: {self.raw_dir}\n"
                "Hint: create data/raw/ and place greenhouse_layout.yaml there."
            )
        layout_candidates = list(self.raw_dir.glob("greenhouse_layout.*"))
        if not layout_candidates:
            raise GreenhouseDatasetError(
                f"No greenhouse_layout.{{json,yaml}} found in {self.raw_dir}\n"
                "Hint: see data/README.md for the expected file format."
            )

    def _load_layout(self) -> GreenhouseLayoutSchema:
        candidates = list(self.raw_dir.glob("greenhouse_layout.*"))
        path = candidates[0]
        with path.open() as f:
            if path.suffix in {".yaml", ".yml"}:
                raw: dict[str, Any] = yaml.safe_load(f)
            else:
                raw = json.load(f)
        return GreenhouseLayoutSchema(**raw)

    def _load_all_experiments(self) -> None:
        events_dir = self.raw_dir / "events"
        if not events_dir.exists():
            logger.warning("No events/ directory found in %s", self.raw_dir)
            return

        all_timestamps: list[float] = []

        for exp_dir in sorted(events_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            eid = exp_dir.name
            meta = self._load_metadata(exp_dir, eid)
            self._metadata[eid] = meta

            csv_path = exp_dir / "events.csv"
            if not csv_path.exists():
                logger.warning("No events.csv in %s; skipping", exp_dir)
                continue

            raw_events, ts = self._parse_events_csv(csv_path, eid)
            self._events[eid] = raw_events
            all_timestamps.extend(ts)

        # Align to common epoch
        if all_timestamps:
            self._epoch = min(all_timestamps)
            for eid, evts in self._events.items():
                for e in evts:
                    e.timestamp -= self._epoch
            logger.info(
                "Loaded %d experiments; epoch aligned to t=%.3f",
                len(self._events),
                self._epoch,
            )
        self._exp_event_index: dict[str, str] = {}
        for eid, evts in self._events.items():
            for e in evts:
                self._exp_event_index[e.event_id] = eid

    def _load_metadata(self, exp_dir: Path, eid: str) -> ExperimentMetadata:
        meta_path = exp_dir / "metadata.json"
        if not meta_path.exists():
            return ExperimentMetadata(
                experiment_id=eid,
                date_start="1970-01-01",
                date_end="1970-01-01",
            )
        with meta_path.open() as f:
            raw: dict[str, Any] = json.load(f)
        raw.setdefault("experiment_id", eid)
        return ExperimentMetadata(**raw)

    def _parse_events_csv(
        self,
        csv_path: Path,
        experiment_id: str,
    ) -> tuple[list[Event], list[float]]:
        """Parse an events.csv file with strict schema validation.

        Parameters
        ----------
        csv_path : Path
        experiment_id : str

        Returns
        -------
        events : list of Event
        raw_timestamps : list of float (before epoch alignment)

        Raises
        ------
        GreenhouseDatasetError
            If required columns are missing or data is malformed.
        """
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            raise GreenhouseDatasetError(
                f"Failed to read {csv_path}: {exc}"
            ) from exc

        missing = _REQUIRED_COLS - set(df.columns)
        if missing:
            raise GreenhouseDatasetError(
                f"{csv_path}: missing required columns: {sorted(missing)}\n"
                f"Found columns: {sorted(df.columns.tolist())}\n"
                "Hint: see data/README.md for the expected schema."
            )

        # Add missing optional columns
        for col, default in _OPTIONAL_COLS.items():
            if col not in df.columns:
                df[col] = default

        # Parse timestamps
        raw_ts = self._parse_timestamps(df["timestamp"], csv_path)
        df["_ts_float"] = raw_ts

        events: list[Event] = []
        for i, row in df.iterrows():
            try:
                e = Event(
                    event_id=str(row["event_id"]),
                    timestamp=float(row["_ts_float"]),
                    x=float(row["x_meters"]),
                    y=float(row["y_meters"]),
                    z=float(row["z_meters"]) if pd.notna(row["z_meters"]) else None,
                    event_type=str(row.get("event_type", "unknown") or "unknown"),
                    severity=float(row["severity"]) if pd.notna(row.get("severity")) else None,
                    source_sensor=str(row["source_sensor"])
                    if pd.notna(row.get("source_sensor"))
                    else None,
                    confidence=float(row["confidence"])
                    if pd.notna(row.get("confidence"))
                    else None,
                )
            except Exception as exc:
                raise GreenhouseDatasetError(
                    f"{csv_path} row {i}: invalid data — {exc}"
                ) from exc
            events.append(e)

        events.sort(key=lambda e: e.timestamp)
        logger.info("Loaded %d events from %s", len(events), csv_path)
        return events, list(raw_ts)

    @staticmethod
    def _parse_timestamps(series: pd.Series, path: Path) -> list[float]:
        """Convert a timestamp column to floats (seconds since Unix epoch)."""
        if pd.api.types.is_float_dtype(series) or pd.api.types.is_integer_dtype(series):
            return series.tolist()

        result: list[float] = []
        for val in series:
            if isinstance(val, (int, float)):
                result.append(float(val))
                continue
            try:
                dt = datetime.fromisoformat(str(val))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                result.append(dt.timestamp())
            except ValueError as exc:
                raise GreenhouseDatasetError(
                    f"{path}: cannot parse timestamp {val!r} — "
                    "expected ISO-8601 string or float seconds"
                ) from exc
        return result

    def _event_exp_id(self, event: Event) -> str:
        return self._exp_event_index.get(event.event_id, "")


def main_cli() -> None:
    """CLI entry-point for prepare-greenhouse-data script."""
    import argparse

    parser = argparse.ArgumentParser(description="Validate and summarise greenhouse data")
    parser.add_argument("--raw", default="data/raw", help="Path to raw data directory")
    args = parser.parse_args()
    ds = GreenhouseDataset(args.raw)
    for eid in ds.experiment_ids:
        evts = ds.events(experiment_id=eid)
        logger.info("Experiment %s: %d events", eid, len(evts))
