"""Greenhouse data preparation pipeline.

Reads from ``data/raw/``, validates, cleans, and writes:
- Intermediate artifacts to ``data/interim/``
- Train/val/test splits to ``data/processed/``
- A summary report to ``data/interim/summary_report.txt``

Usage::

    python scripts/prepare_greenhouse_data.py \
        --raw data/raw \
        --interim data/interim \
        --processed data/processed
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from learned_density.data.greenhouse_loader import GreenhouseDataset, GreenhouseDatasetError
from learned_density.data.splits import sequential_split, leave_one_out_splits
from learned_density.data.schemas import Event

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def events_to_df(events: list[Event]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": e.event_id,
                "timestamp": e.timestamp,
                "x_meters": e.x,
                "y_meters": e.y,
                "z_meters": e.z,
                "event_type": e.event_type,
                "severity": e.severity,
                "source_sensor": e.source_sensor,
                "confidence": e.confidence,
            }
            for e in events
        ]
    )


def write_summary(dataset: GreenhouseDataset, out_dir: Path) -> None:
    lines: list[str] = ["=== Greenhouse Data Summary ===\n"]

    all_events = dataset.events()
    lines.append(f"Total experiments: {len(dataset.experiment_ids)}")
    lines.append(f"Total events: {len(all_events)}")
    if all_events:
        ts = [e.timestamp for e in all_events]
        lines.append(f"Time range: [{min(ts):.2f}, {max(ts):.2f}] s")

    lines.append("\nPer-experiment summary:")
    for eid in dataset.experiment_ids:
        evts = dataset.events(experiment_id=eid)
        if evts:
            xs = [e.x for e in evts]
            ys = [e.y for e in evts]
            lines.append(
                f"  {eid}: {len(evts)} events  "
                f"x∈[{min(xs):.2f},{max(xs):.2f}]  "
                f"y∈[{min(ys):.2f},{max(ys):.2f}]"
            )
        else:
            lines.append(f"  {eid}: 0 events")

    report = "\n".join(lines) + "\n"
    report_path = out_dir / "summary_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)
    logger.info("Summary written to %s", report_path)
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare greenhouse data")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--interim", default="data/interim")
    parser.add_argument("--processed", default="data/processed")
    args = parser.parse_args()

    raw_dir = Path(args.raw)
    interim_dir = Path(args.interim)
    processed_dir = Path(args.processed)

    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading from %s", raw_dir)
    try:
        dataset = GreenhouseDataset(raw_dir)
    except GreenhouseDatasetError as e:
        logger.error("Data loading failed:\n%s", e)
        sys.exit(1)

    # Write cleaned events per experiment to interim/
    for eid in dataset.experiment_ids:
        evts = dataset.events(experiment_id=eid)
        df = events_to_df(evts)
        out_path = interim_dir / f"{eid}_clean.csv"
        df.to_csv(out_path, index=False)
        logger.info("Wrote %d events to %s", len(evts), out_path)

    # Global sequential split
    all_events = dataset.events()
    split = sequential_split(all_events, train_frac=0.70, val_frac=0.15)

    for subset_name, batch in [("train", split.train), ("val", split.val), ("test", split.test)]:
        df = events_to_df(batch.events)
        out_path = processed_dir / f"{subset_name}.csv"
        df.to_csv(out_path, index=False)
        logger.info("Wrote %s split: %d events → %s", subset_name, len(batch.events), out_path)

    # LOO splits
    batches_by_exp = {eid: dataset.events(experiment_id=eid) for eid in dataset.experiment_ids}
    loo_splits = leave_one_out_splits(batches_by_exp)
    loo_dir = processed_dir / "loo"
    loo_dir.mkdir(exist_ok=True)
    for sp in loo_splits:
        eid = sp.test.experiment_id or f"fold_{sp.fold_id}"
        events_to_df(sp.train.events).to_csv(loo_dir / f"{eid}_train.csv", index=False)
        events_to_df(sp.test.events).to_csv(loo_dir / f"{eid}_test.csv", index=False)

    # Summary report
    write_summary(dataset, interim_dir)


if __name__ == "__main__":
    main()
