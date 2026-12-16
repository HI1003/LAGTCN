"""Forecast-accuracy and hierarchy-coherence metrics."""

from __future__ import annotations

import numpy as np


def forecast_metrics(
    true_values: np.ndarray,
    predictions: np.ndarray,
    epsilon: float = 1e-8,
    *,
    scale: np.ndarray | None = None,
) -> dict[str, float]:
    """Return aggregate metrics for arrays shaped ``[samples,nodes,horizon]``."""
    true_values = np.asarray(true_values, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if true_values.shape != predictions.shape or true_values.ndim != 3:
        raise ValueError(
            "true_values and predictions must share shape [samples,nodes,horizon]"
        )
    if not np.isfinite(true_values).all() or not np.isfinite(predictions).all():
        raise ValueError("metric inputs contain NaN or Inf")
    errors = predictions - true_values
    absolute_errors = np.abs(errors)
    # Pool all included origins, nodes and leads before dividing.
    wape = float(absolute_errors.sum() / max(np.abs(true_values).sum(), epsilon))
    result = {
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "wape": wape,
        "wape_pct": 100.0 * wape,
        "smape": float(
            np.mean(
                2.0
                * absolute_errors
                / np.maximum(np.abs(true_values) + np.abs(predictions), epsilon)
            )
        ),
    }

    if scale is not None:
        scale = np.asarray(scale, dtype=np.float64)
        if (scale.shape != (true_values.shape[1],) or not np.isfinite(scale).all()
                or (scale <= 0).any()):
            raise ValueError("expected a positive training scale per node")
        result["smase"] = float(np.mean(absolute_errors.mean(axis=(0, 2)) / scale))
    return result


def seasonal_scale(train_values: np.ndarray) -> np.ndarray:
    """Node-wise absolute 24-hour seasonal errors using original training loads."""
    values = np.asarray(train_values, dtype=np.float64)
    if values.ndim != 2 or len(values) <= 24:
        raise ValueError("need more than 24 training hours per node")
    scale = np.abs(values[24:] - values[:-24]).mean(axis=0)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("sMASE is undefined for a nonpositive or invalid training scale")
    return scale


def score_forecast(truth, predictions, matrix, scale, level_ids, *, observed_mask=None):
    """Overall and per-level scores, plus the all-node profile by lead."""
    levels = np.asarray(level_ids)
    if levels.shape != (truth.shape[1],):
        raise ValueError("level IDs must match node count")
    result = {
        **forecast_metrics(truth, predictions, scale=scale),
        **coherence_metrics(predictions, matrix),
        "by_level": {
            str(int(level)): forecast_metrics(
                truth[:, levels == level, :], predictions[:, levels == level, :],
                scale=scale[levels == level],
            ) for level in np.unique(levels)
        },
        "by_lead": {
            str(h + 1): forecast_metrics(truth[:, :, h:h+1], predictions[:, :, h:h+1], scale=scale)
            for h in range(truth.shape[-1])
        },
    }
    if observed_mask is not None:
        if observed_mask.dtype != np.bool_ or observed_mask.shape != truth.shape:
            raise ValueError("expected a boolean mask matching the forecast targets")
        # Describe the target mix without changing the original scoring protocol.
        flagged = ~observed_mask
        result["target_coverage"] = {
            "total_cells": int(flagged.size),
            "flagged_cells": int(flagged.sum()),
            "total_origins": len(flagged),
            "flagged_origins": int(flagged.any(axis=(1, 2)).sum()),
        }
    return result


def coherence_metrics(
    predictions: np.ndarray,
    sum_matrix: np.ndarray,
    bottom_start_idx: int | None = None,
) -> dict[str, float]:
    """Measure deviation from ``y = S b`` without modifying predictions."""
    predictions = np.asarray(predictions, dtype=np.float64)
    sum_matrix = np.asarray(sum_matrix, dtype=np.float64)
    if predictions.ndim != 3 or sum_matrix.ndim != 2:
        raise ValueError("predictions must be 3D and sum_matrix must be 2D")
    node_count = predictions.shape[1]
    bottom_count = sum_matrix.shape[1]
    if sum_matrix.shape[0] != node_count:
        raise ValueError("sum_matrix row count does not match predictions")
    bottom_start = (
        node_count - bottom_count
        if bottom_start_idx is None
        else int(bottom_start_idx)
    )
    bottom = predictions[:, bottom_start : bottom_start + bottom_count, :]
    coherent = np.einsum("nb,sbh->snh", sum_matrix, bottom)
    residual = predictions - coherent
    return {
        "coherence_mae": float(np.mean(np.abs(residual))),
        "coherence_rmse": float(np.sqrt(np.mean(residual**2))),
        "coherence_max_abs": float(np.max(np.abs(residual))),
    }
