"""Nonnegative hierarchical reconciliation in original load units.

BU clips bottom forecasts. TD-FP allocates the clipped system forecast directly
by positive bottom shares (uniform if all are zero). MinT-SHR fits a separate
Ledoit-Wolf covariance for each lead using validation residuals, then solves
nonnegative least squares. Each method rebuilds every level with S @ bottom.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from .metrics import score_forecast

RECONCILIATION_VERSION = "nonnegative_leadwise_v1"

METHODS = ("bu", "td_fp", "mint_shrink")

NNLS_PARALLEL_THRESHOLD = 1000
_NNLS_WORKER_STATE = None
_NNLS_WORKER_LIMITER = None


def _init_nnls_worker(
    design: np.ndarray,
    targets: np.ndarray,
    maxiter: int,
) -> None:
    """Initialize fork workers while pinning each worker's BLAS to one thread."""
    global _NNLS_WORKER_STATE, _NNLS_WORKER_LIMITER
    _NNLS_WORKER_STATE = (design, targets, maxiter)
    try:
        from threadpoolctl import threadpool_limits
        _NNLS_WORKER_LIMITER = threadpool_limits(limits=1, user_api="blas")
    except ImportError:
        _NNLS_WORKER_LIMITER = None


def _solve_nnls_worker(column_index: int) -> tuple[int, np.ndarray | None]:
    """Solve one column in a worker; None preserves the clipped fallback."""
    from scipy.optimize import nnls

    design, targets, maxiter = _NNLS_WORKER_STATE
    try:
        solution, _ = nnls(
            design, targets[column_index], maxiter=maxiter
        )
        return column_index, solution
    except (RuntimeError, np.linalg.LinAlgError):
        return column_index, None


def _as_3d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"Expected predictions with 2D/3D shape, got {arr.shape}")
    if not arr.size or not np.isfinite(arr).all():
        raise ValueError("forecasts and observations must be finite and nonempty")
    return arr


def _validate_structure(y_hat: np.ndarray, sum_matrix: np.ndarray, bottom_start_idx: int | None) -> tuple[np.ndarray, int]:
    S = np.asarray(sum_matrix, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"sum_matrix must be 2D, got {S.shape}")
    num_nodes = y_hat.shape[1]
    num_bottom = S.shape[1]
    if S.shape[0] != num_nodes:
        raise ValueError(f"sum_matrix rows {S.shape[0]} != node count {num_nodes}")
    if not num_bottom or not np.isfinite(S).all() or np.any(S < 0):
        raise ValueError("sum_matrix must be nonnegative for nonnegativity-by-construction.")
    if bottom_start_idx is None:
        bottom_start_idx = num_nodes - num_bottom
    bottom_start_idx = int(bottom_start_idx)
    if bottom_start_idx < 0 or bottom_start_idx + num_bottom > num_nodes:
        raise ValueError(
            f"Invalid bottom index range [{bottom_start_idx}, {bottom_start_idx + num_bottom}) "
            f"for num_nodes={num_nodes}."
        )
    identity_block = S[bottom_start_idx:bottom_start_idx + num_bottom, :]
    if not np.array_equal(identity_block, np.eye(num_bottom)):
        raise ValueError("sum_matrix bottom block must be the identity (bottom rows map to themselves).")
    return S, bottom_start_idx


def _coherence_stats(y_tilde: np.ndarray, S: np.ndarray, bottom_start: int) -> dict:
    num_bottom = S.shape[1]
    bottom = y_tilde[:, bottom_start:bottom_start + num_bottom, :]
    residual = y_tilde - np.einsum("nb,sbh->snh", S, bottom)
    return {
        "coherence_residual_max_abs": float(np.max(np.abs(residual))) if residual.size else 0.0,
        "coherence_residual_mean_abs": float(np.mean(np.abs(residual))) if residual.size else 0.0,
    }


def coherence_stats(
    predictions: np.ndarray,
    sum_matrix: np.ndarray,
    *,
    bottom_start_idx: int | None = None,
) -> dict:
    """Coherence residual and minimum of an arbitrary forecast block.

    Intended for diagnosing base forecasts (and sanity-checking true values)
    against the same summing matrix used for reconciliation.
    """
    values = _as_3d(predictions)
    S, bottom_start = _validate_structure(values, sum_matrix, bottom_start_idx)
    stats = _coherence_stats(values, S, bottom_start)
    stats["min_value"] = float(values.min()) if values.size else 0.0
    return stats


def _finalize(b_tilde: np.ndarray, S: np.ndarray, bottom_start: int, diag: dict, start_time: float) -> tuple[np.ndarray, dict]:
    y_tilde = np.einsum("nb,sbh->snh", S, b_tilde)
    diag.update(_coherence_stats(y_tilde, S, bottom_start))
    diag["min_prediction"] = float(y_tilde.min()) if y_tilde.size else 0.0
    diag["runtime_sec"] = float(time.perf_counter() - start_time)
    diag["reconcile_version"] = RECONCILIATION_VERSION
    return y_tilde, diag


def reconcile_bu(
    base_predictions: np.ndarray,
    sum_matrix: np.ndarray,
    *,
    bottom_start_idx: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Nonnegative Bottom-Up: b_tilde = max(b_hat, 0), y_tilde = S b_tilde."""
    start = time.perf_counter()
    y_hat = _as_3d(base_predictions)
    S, bottom_start = _validate_structure(y_hat, sum_matrix, bottom_start_idx)
    num_bottom = S.shape[1]

    bottom = y_hat[:, bottom_start:bottom_start + num_bottom, :]
    negative = bottom < 0
    b_tilde = np.clip(bottom, 0.0, None)
    diag = {
        "method": "bu",
        "solver": "positive_part",
        "n_samples": int(y_hat.shape[0]),
        "n_horizons": int(y_hat.shape[2]),
        "n_negative_bottom_clipped": int(negative.sum()),
        "negative_bottom_fraction": float(negative.mean()) if negative.size else 0.0,
        "n_failures": 0,
    }
    return _finalize(b_tilde, S, bottom_start, diag, start)


def reconcile_td_fp(
    base_predictions: np.ndarray,
    sum_matrix: np.ndarray,
    *,
    bottom_start_idx: int | None = None,
    epsilon: float = 1e-12,
) -> tuple[np.ndarray, dict]:
    """Nonnegative forecast-proportion Top-Down.

    Proportions come from the positive part of the bottom base forecasts
    (uniform when their sum is zero); the disaggregated total is the positive
    part of the top base forecast.
    """
    start = time.perf_counter()
    y_hat = _as_3d(base_predictions)
    S, bottom_start = _validate_structure(y_hat, sum_matrix, bottom_start_idx)
    num_bottom = S.shape[1]

    if bottom_start == 0 or not np.all(S[0] == 1):
        raise ValueError("TD-FP expects the system total at node zero")
    top_hat = y_hat[:, 0:1, :]
    negative_top = top_hat < 0
    top_plus = np.clip(top_hat, 0.0, None)  # [S,1,H]

    bottom_plus = np.clip(y_hat[:, bottom_start:bottom_start + num_bottom, :], 0.0, None)
    denom = bottom_plus.sum(axis=1, keepdims=True)  # [S,1,H]
    zero_denom = denom <= epsilon
    safe_denom = np.where(zero_denom, 1.0, denom)
    proportions = np.where(zero_denom, 1.0 / num_bottom, bottom_plus / safe_denom)
    b_tilde = proportions * top_plus

    diag = {
        "method": "td_fp",
        "solver": "forecast_proportions_positive_part",
        "n_samples": int(y_hat.shape[0]),
        "n_horizons": int(y_hat.shape[2]),
        "n_negative_top_clipped": int(negative_top.sum()),
        "n_zero_denominator_columns": int(zero_denom.sum()),
        "epsilon": float(epsilon),
        "n_failures": 0,
    }
    return _finalize(b_tilde, S, bottom_start, diag, start)


def estimate_mint_shrink_weight(
    validation_predictions: np.ndarray,
    validation_true_values: np.ndarray,
) -> np.ndarray:
    """Estimate the MinT-SHR covariance using validation residuals only."""
    y_hat = _as_3d(validation_predictions)
    y_true = _as_3d(validation_true_values)
    if y_hat.shape != y_true.shape:
        raise ValueError(f"true_values shape {y_true.shape} != base_predictions shape {y_hat.shape}")
    if len(y_hat) < 2:
        raise ValueError("each lead needs at least two validation origins")
    from sklearn.covariance import LedoitWolf

    weights = []
    for h in range(y_hat.shape[2]):
        residuals = y_true[:, :, h] - y_hat[:, :, h]
        cov = LedoitWolf(assume_centered=False).fit(residuals).covariance_
        if not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0:
            raise ValueError(f"invalid validation covariance at lead {h + 1}")
        weights.append(cov)
    return np.stack(weights)


def _whitening_factor(W: np.ndarray | None, num_nodes: int, ridge: float = 1e-10) -> np.ndarray | None:
    """L such that L'L = W^{-1}; None means identity."""
    if W is None:
        return None
    W = np.asarray(W, dtype=np.float64)
    if W.shape != (num_nodes, num_nodes):
        raise ValueError(f"W shape {W.shape} != ({num_nodes}, {num_nodes})")
    if not np.isfinite(W).all() or not np.allclose(W, W.T):
        raise ValueError("expected a finite, symmetric weight matrix")
    eigenvalues, eigenvectors = np.linalg.eigh(W)
    floor = max(ridge, ridge * float(eigenvalues.max())) if eigenvalues.size else ridge
    eigenvalues = np.clip(eigenvalues, floor, None)
    return (eigenvectors / np.sqrt(eigenvalues)).T  # rows scaled by 1/sqrt(lambda)


def reconcile_mint_shrink(
    base_predictions: np.ndarray,
    sum_matrix: np.ndarray,
    *,
    mint_weight: np.ndarray,
    bottom_start_idx: int | None = None,
    nnls_workers: int = 1,
) -> tuple[np.ndarray, dict]:
    """Reconcile each lead independently with the corresponding validation weight."""
    started = time.perf_counter()
    y = _as_3d(base_predictions)
    matrix, bottom_start = _validate_structure(y, sum_matrix, bottom_start_idx)
    if mint_weight is None:
        raise ValueError("MinT-SHR requires validation weights")
    weights = np.asarray(mint_weight, dtype=np.float64)
    if weights.ndim == 2:
        # Direct callers may supply one custom matrix. The CLI always fits per lead.
        return _solve_mint(y, matrix, mint_weight=weights, bottom_start_idx=bottom_start,
                           nnls_workers=nnls_workers)
    if weights.shape != (y.shape[2], y.shape[1], y.shape[1]):
        raise ValueError("expected one [nodes,nodes] covariance per forecast lead")
    out = np.empty_like(y)
    per_lead = []
    for h, weight in enumerate(weights):
        out[:, :, h:h+1], summary = _solve_mint(
            y[:, :, h:h+1], matrix, mint_weight=weight, bottom_start_idx=bottom_start,
            nnls_workers=nnls_workers,
        )
        per_lead.append(summary)
    failures = sum(x["n_failures"] for x in per_lead)
    diagnostics = {
        "method": "mint_shrink", "solver": "scipy.optimize.nnls",
        "weight_mode": "per_lead", "n_samples": len(y), "n_horizons": y.shape[2],
        "n_columns": len(y) * y.shape[2],
        "n_nnls_solves": sum(x["n_nnls_solves"] for x in per_lead),
        "n_failures": failures, "failure_fallback": "clipped_unconstrained" if failures else None,
        "by_lead": per_lead, "min_prediction": float(out.min()),
        "reconcile_version": RECONCILIATION_VERSION,
        **_coherence_stats(out, matrix, bottom_start),
        "runtime_sec": time.perf_counter() - started,
    }
    return out, diagnostics


def _solve_mint(
    base_predictions: np.ndarray,
    sum_matrix: np.ndarray,
    *,
    mint_weight: np.ndarray,
    bottom_start_idx: int | None = None,
    nnls_workers: int = 1,
) -> tuple[np.ndarray, dict]:
    """Nonnegative MinT-SHR: per sample/horizon NNLS in bottom space.

    A column whose unconstrained MinT solution is already nonnegative keeps
    that solution — it is the exact NNLS optimum there — so NNLS runs only
    where the nonnegativity constraint is active (any strictly negative
    entry). Columns where NNLS fails fall back to the clipped unconstrained
    solution (still nonnegative and coherent) and are counted in
    ``n_failures``.
    """
    import scipy
    from scipy.optimize import nnls

    start = time.perf_counter()
    y_hat = _as_3d(base_predictions)
    S, bottom_start = _validate_structure(y_hat, sum_matrix, bottom_start_idx)
    num_samples, num_nodes, num_horizons = y_hat.shape
    num_bottom = S.shape[1]

    L = _whitening_factor(mint_weight, num_nodes)
    S_w = S if L is None else L @ S
    G = np.linalg.pinv(S_w)  # [B, N]; SVD-based, avoids squaring the condition number
    nnls_maxiter = 3 * num_bottom
    # SciPy 1.15.3 accepts atol but does not pass it to its NNLS solver.
    columns = y_hat.transpose(0, 2, 1).reshape(-1, num_nodes)  # [(S*H), N]
    whitened = columns if L is None else columns @ L.T
    b_unconstrained = whitened @ G.T  # [(S*H), B]

    needs_nnls = b_unconstrained.min(axis=1) < 0.0
    b_solution = np.clip(b_unconstrained, 0.0, None)  # exact where needs_nnls is False

    nnls_indices = np.flatnonzero(needs_nnls)
    requested_workers = max(1, int(nnls_workers))
    fork_available = "fork" in mp.get_all_start_methods()
    use_parallel = (
        requested_workers > 1
        and nnls_indices.size >= NNLS_PARALLEL_THRESHOLD
        and fork_available
    )
    effective_workers = min(requested_workers, int(nnls_indices.size)) if use_parallel else 1
    parallel_start_method = "fork" if use_parallel else None
    pool_chunksize = None
    blas_thread_limit = 1

    n_failures = 0
    if use_parallel:
        pool_chunksize = max(
            1, int(nnls_indices.size) // (effective_workers * 32)
        )
        context = mp.get_context("fork")
        with context.Pool(
            processes=effective_workers,
            initializer=_init_nnls_worker,
            initargs=(S_w, whitened, nnls_maxiter),
        ) as pool:
            for col, solution in pool.imap_unordered(
                _solve_nnls_worker,
                nnls_indices.tolist(),
                chunksize=pool_chunksize,
            ):
                if solution is None:
                    n_failures += 1
                else:
                    b_solution[col] = solution
    else:
        try:
            from threadpoolctl import threadpool_limits
            blas_context = threadpool_limits(limits=1, user_api="blas")
        except ImportError:
            blas_context = contextlib.nullcontext()
            blas_thread_limit = None
        with blas_context:
            for col in nnls_indices:
                try:
                    b_solution[col], _ = nnls(
                        S_w, whitened[col], maxiter=nnls_maxiter
                    )
                except (RuntimeError, np.linalg.LinAlgError):
                    n_failures += 1  # keep the clipped unconstrained fallback
    b_tilde = b_solution.reshape(num_samples, num_horizons, num_bottom).transpose(0, 2, 1)

    diag = {
        "method": "mint_shrink",
        "solver": "scipy.optimize.nnls",
        "weight_mode": "supplied_matrix",
        "n_samples": int(num_samples),
        "n_horizons": int(num_horizons),
        "n_columns": int(columns.shape[0]),
        "n_nnls_solves": int(needs_nnls.sum()),
        "nnls_maxiter": int(nnls_maxiter),
        "scipy_version": scipy.__version__,
        "blas_thread_limit": blas_thread_limit,
        "nnls_workers_requested": requested_workers,
        "nnls_workers_effective": effective_workers,
        "nnls_parallel_threshold": NNLS_PARALLEL_THRESHOLD,
        "nnls_parallel_start_method": parallel_start_method,
        "nnls_pool_chunksize": pool_chunksize,
        "fork_available": fork_available,
        "unconstrained_feasibility_tolerance": 0.0,
        "n_failures": int(n_failures),
        "failure_fallback": "clipped_unconstrained" if n_failures else None,
    }
    return _finalize(b_tilde, S, bottom_start, diag, start)


def apply_reconciliation(
    method: str,
    base_predictions: np.ndarray,
    sum_matrix: np.ndarray,
    *,
    bottom_start_idx: int | None = None,
    mint_weight: np.ndarray | None = None,
    nnls_workers: int = 1,
) -> tuple[np.ndarray, dict]:
    """Apply one of the three reported methods: BU, TD-FP, or MinT-SHR.

    ``mint_weight`` must be estimated from validation residuals with
    :func:`estimate_mint_shrink_weight`; requiring it here prevents accidental
    covariance estimation on test targets.
    """
    name = str(method).lower().strip().replace("-", "_")
    if name == "bu":
        return reconcile_bu(base_predictions, sum_matrix, bottom_start_idx=bottom_start_idx)
    if name in {"td_fp", "tdfp", "td"}:
        return reconcile_td_fp(base_predictions, sum_matrix, bottom_start_idx=bottom_start_idx)
    if name == "mint_shrink":
        if mint_weight is None:
            raise ValueError(
                "mint_shrink requires a covariance matrix estimated from validation data"
            )
        return reconcile_mint_shrink(
            base_predictions,
            sum_matrix,
            mint_weight=mint_weight,
            bottom_start_idx=bottom_start_idx,
            nnls_workers=nnls_workers,
        )
    raise ValueError(f"Unsupported reconciliation method '{method}'.")


def _load_prediction_archive(path: Path, split: str, matrix: np.ndarray) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        required = {"predictions", "target_timestamps", "node_names"}
        if split == "validation":
            required.add("true_values")
        if missing := required.difference(archive.files):
            raise ValueError(f"{path} lacks {sorted(missing)}")
        data = {key: archive[key] for key in archive.files}
    if "method" in data:
        raise ValueError("use the original base predictions, not a reconciled archive")
    if "split" in data and data["split"].item() != split:
        raise ValueError(f"{path} is not the {split} partition")
    values = _as_3d(data["predictions"])
    _validate_structure(values, matrix, None)
    if "sum_matrix" in data and not np.array_equal(matrix, data["sum_matrix"]):
        raise ValueError("archive uses a different summing matrix or node order")
    names = data["node_names"]
    if names.shape != (values.shape[1],) or len(np.unique(names)) != len(names):
        raise ValueError("invalid node names")
    times = data["target_timestamps"].astype("datetime64[s]")
    if times.shape != (len(values), values.shape[2]) or np.isnat(times).any():
        raise ValueError("invalid target timestamps")
    if any((np.diff(times, axis=axis) != np.timedelta64(1, "h")).any() for axis in (0, 1)):
        raise ValueError("non-hourly target timestamps")
    if "true_values" in data and data["true_values"].shape != values.shape:
        raise ValueError("archive targets do not match prediction shape")
    if ("observed_mask" in data) != ("build_id" in data):
        raise ValueError("incomplete data provenance in prediction archive")
    if "observed_mask" in data:
        mask = data["observed_mask"]
        if mask.dtype != np.bool_ or mask.shape != values.shape:
            raise ValueError("observed_mask must be boolean and match the predictions")
    data["target_timestamps"] = times
    return data


def validation_weights(base: dict, validation: dict) -> np.ndarray:
    """Check split provenance before using any validation observations."""
    for split, archive in (("test", base), ("validation", validation)):
        for field in ("split", "run_id", "sum_matrix"):
            if field not in archive:
                raise ValueError(f"MinT-SHR requires {field} in the {split} archive")
        if archive["split"].item() != split or not str(archive["run_id"].item()).strip():
            raise ValueError(f"invalid split or run_id in the {split} archive")
    for field in ("run_id", "data_version_id", "build_id", "node_names", "sum_matrix",
                  "level_ids", "seasonal_scale"):
        if not np.array_equal(base.get(field), validation.get(field)):
            raise ValueError(f"different {field} in validation and test archives")
    if validation["predictions"].shape[1:] != base["predictions"].shape[1:]:
        raise ValueError("different node count or forecast horizon")
    if validation["target_timestamps"].max() >= base["target_timestamps"].min():
        raise ValueError("validation targets must strictly precede all test targets")
    return estimate_mint_shrink_weight(validation["predictions"], validation["true_values"])


def _save_outputs(output: Path, archive: dict, diagnostics: dict) -> None:
    """Stage both files, publishing the forecast last without overwriting a run."""
    report = output.with_suffix(".json")
    text = json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".lagtcn-") as folder:
        staged_npz = Path(folder) / "forecast.npz"
        staged_json = Path(folder) / "diagnostics.json"
        np.savez_compressed(staged_npz, **archive)
        staged_json.write_text(text, encoding="utf-8")
        # Same-directory hard links publish complete files and fail if a
        # concurrent writer has already claimed either name.
        os.link(staged_json, report)
        try:
            os.link(staged_npz, output)
        except BaseException:
            if report.exists() and report.samefile(staged_json):
                report.unlink()
            raise


def main(argv: list[str] | None = None) -> None:
    """Command-line interface for reconciling a saved LAGTCN forecast."""
    parser = argparse.ArgumentParser(description="Apply BU, TD-FP, or MinT-SHR")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--base-archive", type=Path, required=True)
    parser.add_argument("--sum-matrix", type=Path, required=True)
    parser.add_argument(
        "--validation-archive",
        type=Path,
        help="Required for MinT-SHR; contains validation predictions and true_values.",
    )
    parser.add_argument("--bottom-start-idx", type=int, default=None)
    parser.add_argument("--nnls-workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    diagnostics_path = args.output.with_suffix(".json")
    for dest in (args.output, diagnostics_path):
        if dest.exists():
            raise FileExistsError(f"output already exists: {dest}")
    if args.nnls_workers < 1:
        parser.error("--nnls-workers must be positive")
    sum_matrix = np.loadtxt(args.sum_matrix, delimiter=",", ndmin=2)
    base_archive = _load_prediction_archive(args.base_archive, "test", sum_matrix)
    if args.bottom_start_idx not in (None, sum_matrix.shape[0] - sum_matrix.shape[1]):
        parser.error("the bottom nodes must be the last rows of the summing matrix")
    base_predictions = base_archive["predictions"]
    mint_weight = None
    if args.method == "mint_shrink":
        if args.validation_archive is None:
            parser.error("--validation-archive is required for mint_shrink")
        if args.validation_archive.samefile(args.base_archive):
            raise ValueError("validation and test inputs cannot be the same file")
        validation = _load_prediction_archive(args.validation_archive, "validation", sum_matrix)
        mint_weight = validation_weights(base_archive, validation)
        del validation
    elif args.validation_archive is not None:
        parser.error("--validation-archive only applies to mint_shrink")

    reconciled, diagnostics = apply_reconciliation(
        args.method,
        base_predictions,
        sum_matrix,
        bottom_start_idx=args.bottom_start_idx,
        mint_weight=mint_weight,
        nnls_workers=args.nnls_workers,
    )
    if diagnostics["n_failures"]:
        raise RuntimeError(f"NNLS failed for {diagnostics['n_failures']} columns, no output saved")
    if args.method == "mint_shrink":
        diagnostics["covariance_estimation"] = "validation_residuals_only"
        diagnostics["estimator"] = "LedoitWolf"
        diagnostics["validation_archive"] = str(args.validation_archive)
    diagnostics["base_archive"] = str(args.base_archive)
    for field in ("run_id", "data_version_id", "build_id"):
        if field in base_archive:
            diagnostics[field] = base_archive[field].item()
    if {"true_values", "seasonal_scale", "level_ids"} <= base_archive.keys():
        diagnostics["metrics"] = score_forecast(
            base_archive["true_values"], reconciled, sum_matrix,
            base_archive["seasonal_scale"], base_archive["level_ids"],
            observed_mask=base_archive.get("observed_mask"),
        )
    base_archive["predictions"] = reconciled
    base_archive["method"] = args.method
    _save_outputs(args.output, base_archive, diagnostics)


if __name__ == "__main__":
    main()
