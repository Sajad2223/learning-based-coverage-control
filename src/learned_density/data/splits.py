"""Time-based train/val/test splits for event data.

No random shuffling — events are temporally correlated so we use
ordered splits only.

Three strategies:
1. ``sequential`` — first 70 % train, next 15 % val, last 15 % test.
2. ``rolling_origin`` — expanding train window, fixed-width val window.
3. ``leave_one_out`` — per-experiment LOO (requires experiment labels).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from .schemas import Event, EventBatch

logger = logging.getLogger(__name__)


@dataclass
class SplitResult:
    """Container for a single train/val/test split.

    Parameters
    ----------
    train : EventBatch
    val : EventBatch
    test : EventBatch
    fold_id : int | None
    """

    train: EventBatch
    val: EventBatch
    test: EventBatch
    fold_id: int | None = None


def sequential_split(
    events: list[Event],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    experiment_id: str | None = None,
) -> SplitResult:
    """Split events sequentially by time.

    Parameters
    ----------
    events : time-sorted list of Event
    train_frac : fraction for training (default 0.70)
    val_frac   : fraction for validation (default 0.15)
    experiment_id : str | None

    Returns
    -------
    SplitResult
    """
    if not events:
        empty = EventBatch(events=[], t_start=0.0, t_end=0.0, experiment_id=experiment_id)
        return SplitResult(train=empty, val=empty, test=empty)

    n = len(events)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_evts = events[:n_train]
    val_evts = events[n_train : n_train + n_val]
    test_evts = events[n_train + n_val :]

    def _batch(evts: list[Event]) -> EventBatch:
        if not evts:
            return EventBatch(
                events=[], t_start=0.0, t_end=0.0, experiment_id=experiment_id
            )
        return EventBatch(
            events=evts,
            t_start=evts[0].timestamp,
            t_end=evts[-1].timestamp,
            experiment_id=experiment_id,
        )

    result = SplitResult(
        train=_batch(train_evts),
        val=_batch(val_evts),
        test=_batch(test_evts),
    )
    logger.info(
        "Sequential split: train=%d, val=%d, test=%d",
        len(train_evts),
        len(val_evts),
        len(test_evts),
    )
    return result


def rolling_origin_splits(
    events: list[Event],
    n_folds: int = 5,
    val_frac: float = 0.10,
    experiment_id: str | None = None,
) -> list[SplitResult]:
    """Rolling-origin (expanding window) splits.

    Produces ``n_folds`` splits.  In fold k:
    * Train: events[0 : k * step]
    * Val:   events[k * step : (k+1) * step]
    where step = len(events) / (n_folds + 1).

    Parameters
    ----------
    events : time-sorted list of Event
    n_folds : int
    val_frac : float (fraction of data per val window)
    experiment_id : str | None

    Returns
    -------
    list of SplitResult (length = n_folds)
    """
    n = len(events)
    step = max(1, int(n * val_frac))
    results: list[SplitResult] = []

    for k in range(n_folds):
        t_start = (k + 1) * step
        t_end = min(t_start + step, n)
        if t_start >= n:
            break

        train_evts = events[:t_start]
        val_evts = events[t_start:t_end]
        test_evts = events[t_end:]

        def _batch(evts: list[Event]) -> EventBatch:
            if not evts:
                return EventBatch(events=[], t_start=0.0, t_end=0.0, experiment_id=experiment_id)
            return EventBatch(
                events=evts,
                t_start=evts[0].timestamp,
                t_end=evts[-1].timestamp,
                experiment_id=experiment_id,
            )

        results.append(
            SplitResult(
                train=_batch(train_evts),
                val=_batch(val_evts),
                test=_batch(test_evts),
                fold_id=k,
            )
        )

    logger.info("Rolling-origin splits: %d folds", len(results))
    return results


def leave_one_out_splits(
    batches_by_experiment: dict[str, list[Event]],
) -> list[SplitResult]:
    """Per-experiment leave-one-out cross-validation splits.

    Parameters
    ----------
    batches_by_experiment : mapping from experiment_id to sorted event list

    Returns
    -------
    list of SplitResult, one per experiment (test = held-out experiment)
    """
    exp_ids = list(batches_by_experiment.keys())
    results: list[SplitResult] = []

    for i, held_out in enumerate(exp_ids):
        train_evts: list[Event] = []
        for eid, evts in batches_by_experiment.items():
            if eid != held_out:
                train_evts.extend(evts)

        train_evts.sort(key=lambda e: e.timestamp)
        test_evts = list(batches_by_experiment[held_out])

        train_batch = EventBatch(
            events=train_evts,
            t_start=train_evts[0].timestamp if train_evts else 0.0,
            t_end=train_evts[-1].timestamp if train_evts else 0.0,
        )
        test_batch = EventBatch(
            events=test_evts,
            t_start=test_evts[0].timestamp if test_evts else 0.0,
            t_end=test_evts[-1].timestamp if test_evts else 0.0,
            experiment_id=held_out,
        )
        empty = EventBatch(events=[], t_start=0.0, t_end=0.0)
        results.append(
            SplitResult(train=train_batch, val=empty, test=test_batch, fold_id=i)
        )

    logger.info("LOO splits: %d folds", len(results))
    return results
