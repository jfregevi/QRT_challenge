"""Leak-free temporal cross-validation splitters and evaluation metrics for QRT."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


def get_sorted_unique_dates(ts: pd.Series) -> np.ndarray:
    """Return chronologically sorted unique TS values."""
    unique_dates = ts.unique()
    return np.sort(unique_dates)


class PurgedTemporalKFold:
    """Contiguous K-fold splitter on TS with a symmetric purge/embargo gap.

    Each fold holds out a contiguous block of dates. Training rows within
    `purge_gap` dates of either boundary of the validation block are dropped
    to prevent 20-day rolling lookback window leakage.
    """

    def __init__(self, n_splits: int = 5, purge_gap: int = 20) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if purge_gap < 0:
            raise ValueError("purge_gap must be non-negative.")
        self.n_splits = n_splits
        self.purge_gap = purge_gap

    def split(self, ts: pd.Series):
        """Yield (train_idx, val_idx) positional integer arrays."""
        sorted_dates = get_sorted_unique_dates(ts)
        date_to_pos = {d: i for i, d in enumerate(sorted_dates)}
        row_date_pos = ts.map(date_to_pos).to_numpy(dtype=np.int32)

        blocks = np.array_split(np.arange(len(sorted_dates), dtype=np.int32), self.n_splits)
        for block in blocks:
            val_start = int(block[0])
            val_end = int(block[-1])

            val_mask = (row_date_pos >= val_start) & (row_date_pos <= val_end)
            train_mask = (row_date_pos < val_start - self.purge_gap) | (
                row_date_pos > val_end + self.purge_gap
            )
            yield np.flatnonzero(train_mask), np.flatnonzero(val_mask)

    def get_fold_assignments(self, ts: pd.Series) -> np.ndarray:
        """Return an integer array of fold IDs (0..n_splits-1) for each row."""
        folds = np.full(len(ts), -1, dtype=np.int8)
        for fold, (_, val_idx) in enumerate(self.split(ts)):
            folds[val_idx] = fold
        return folds


class WalkForwardTemporalSplit:
    """Strictly causal expanding-window temporal splitter with purge gap."""

    def __init__(
        self, n_splits: int = 5, min_train_dates: int = 800, purge_gap: int = 20
    ) -> None:
        self.n_splits = n_splits
        self.min_train_dates = min_train_dates
        self.purge_gap = purge_gap

    def split(self, ts: pd.Series):
        """Yield (train_idx, val_idx) positional integer arrays."""
        sorted_dates = get_sorted_unique_dates(ts)
        n_dates = len(sorted_dates)
        if n_dates <= self.min_train_dates + self.purge_gap:
            raise ValueError("Not enough dates for walk-forward split.")

        date_to_pos = {d: i for i, d in enumerate(sorted_dates)}
        row_date_pos = ts.map(date_to_pos).to_numpy(dtype=np.int32)

        eval_dates = np.arange(self.min_train_dates + self.purge_gap, n_dates, dtype=np.int32)
        blocks = np.array_split(eval_dates, self.n_splits)
        for block in blocks:
            val_start = int(block[0])
            val_end = int(block[-1])
            val_mask = (row_date_pos >= val_start) & (row_date_pos <= val_end)
            train_mask = row_date_pos < (val_start - self.purge_gap)
            yield np.flatnonzero(train_mask), np.flatnonzero(val_mask)


def make_recent_holdout_split(
    ts: pd.Series, n_holdout_dates: int = 120, purge_gap: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx) for the final `n_holdout_dates` out-of-time."""
    sorted_dates = get_sorted_unique_dates(ts)
    n_dates = len(sorted_dates)
    val_start = n_dates - n_holdout_dates
    date_to_pos = {d: i for i, d in enumerate(sorted_dates)}
    row_date_pos = ts.map(date_to_pos).to_numpy(dtype=np.int32)

    train_idx = np.flatnonzero(row_date_pos < (val_start - purge_gap))
    val_idx = np.flatnonzero(row_date_pos >= val_start)
    return train_idx, val_idx


def evaluate_predictions(
    y_true_cont: np.ndarray,
    y_pred: np.ndarray,
    ts: pd.Series,
    folds: np.ndarray | None = None,
    threshold: float = 0.0,
    name: str = "Model",
) -> dict:
    """Compute directional accuracy, top-decile confidence accuracy, and daily win rate."""
    y_bin = (y_true_cont > 0).astype(np.int8)
    pred_bin = (y_pred > threshold).astype(np.int8)
    correct = (y_bin == pred_bin).astype(np.float32)

    acc_pct = float(accuracy_score(y_bin, pred_bin) * 100.0)
    pos_share_pct = float(pred_bin.mean() * 100.0)

    margin = np.abs(y_pred - threshold)
    cutoff = np.quantile(margin, 0.90)
    top10_mask = margin >= cutoff
    top10_acc_pct = float(correct[top10_mask].mean() * 100.0)

    daily_acc = pd.Series(correct).groupby(ts.to_numpy()).mean()
    daily_win_rate_pct = float((daily_acc > 0.5).mean() * 100.0)

    metrics = {
        "model": name,
        "cv_acc_pct": acc_pct,
        "top10_acc_pct": top10_acc_pct,
        "daily_win_rate_pct": daily_win_rate_pct,
        "pos_share_pct": pos_share_pct,
    }

    if folds is not None:
        fold_accs = []
        for f in sorted(np.unique(folds)):
            if f < 0:
                continue
            mask = folds == f
            fold_accs.append(float(accuracy_score(y_bin[mask], pred_bin[mask]) * 100.0))
        metrics["fold_accs_pct"] = fold_accs
        metrics["min_fold_pct"] = float(np.min(fold_accs))
        metrics["std_fold_pct"] = float(np.std(fold_accs))

    return metrics
