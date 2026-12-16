"""Data loading and leakage-safe window construction for LAGTCN."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .graphs import checked_hierarchy
from .provenance import read_provenance
from .settings import FINAL, SETTINGS, dataset_paths

RAW_CSV_BY_DATASET = {name: spec.csv_name for name, spec in SETTINGS.items()}
TARGET_TIMESTAMP_SPLIT_VERSION = "target_timestamp_80_10_10_v1"


class WindowDataset(Dataset):
    """A lazy set of forecasting windows backed by one time-series array."""

    def __init__(
        self,
        values: np.ndarray,
        starts: list[int],
        input_length: int,
        output_length: int,
        time_index: pd.DatetimeIndex,
    ) -> None:
        self.values = values
        self.starts = [int(start) for start in starts]
        self.input_length = int(input_length)
        self.output_length = int(output_length)
        self.time_index = time_index

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[index]
        split = start + self.input_length
        stop = split + self.output_length
        features = self.values[start:split].transpose(1, 2, 0).copy()
        targets = self.values[split:stop, :, 0].T.copy()
        return torch.from_numpy(features), torch.from_numpy(targets)

    @property
    def target_timestamps(self) -> list[list[str]]:
        return [
            [
                str(timestamp)
                for timestamp in self.time_index[
                    start + self.input_length : start + self.input_length + self.output_length
                ]
            ]
            for start in self.starts
        ]


class HierarchicalLoadDataset:
    """Load one preprocessed GEFCom hierarchy.

    Current builds include a provenance manifest, ``node_values.npy``, JSON normalization,
    ``hierarchy.csv``, ``sum_matrix.csv``, ``hierarchy_info.json``, an adjacency file,
    and the dataset's timestamped CSV.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        value_file: str = "node_values.npy",
        adjacency_file: str = "adj_hierarchy.npy",
        raw_csv_file: str | None = None,
        trust_legacy_params: bool = False,
    ) -> None:
        structure, self.dataset_dir = dataset_paths(Path(dataset_dir))
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError(f"dataset directory not found: {self.dataset_dir}")

        if not (self.dataset_dir / value_file).is_file():
            raise FileNotFoundError(
                f"Missing {self.dataset_dir / value_file}. Prepare the dataset first with "
                f"python -m data_preparation.prepare --dataset {structure.name}"
            )
        self.values = np.load(self.dataset_dir / value_file).astype(np.float32)
        if self.values.ndim != 3:
            raise ValueError(
                f"node values must have shape [time,nodes,features], got {self.values.shape}"
            )
        if not np.isfinite(self.values).all():
            raise ValueError("node values contain NaN or Inf")
        self.time_length, self.num_nodes, self.input_dim = self.values.shape

        self.adjacency = np.load(self.dataset_dir / adjacency_file).astype(np.float32)
        if self.adjacency.shape != (self.num_nodes, self.num_nodes):
            raise ValueError("adjacency shape does not match node count")
        if not np.isfinite(self.adjacency).all() or np.any(self.adjacency < 0):
            raise ValueError("adjacency must be finite and nonnegative")

        self.hierarchy_info, matrix, graphs = checked_hierarchy(self.dataset_dir)
        self.node_names = [str(node) for node in self.hierarchy_info["node_order"]]
        if len(self.node_names) != self.num_nodes:
            raise ValueError("node count differs from the hierarchy")
        self.middle_levels = self.hierarchy_info["middle_levels"]
        self.sum_matrix = matrix.astype(np.float32)
        self.num_bottom_nodes = self.sum_matrix.shape[1]
        self.bottom_start_idx = self.num_nodes - self.num_bottom_nodes
        expected = {"adj_hierarchy.npy": graphs[0], "adj_HGNN.npy": graphs[1]}
        if adjacency_file in expected and not np.array_equal(self.adjacency, expected[adjacency_file]):
            raise ValueError(f"{adjacency_file} disagrees with hierarchy.csv")

        dataset_name = structure.name
        csv_name = raw_csv_file or RAW_CSV_BY_DATASET.get(dataset_name)
        if not csv_name:
            raise ValueError(
                f"unknown dataset {dataset_name!r}; pass raw_csv_file explicitly"
            )
        self.build_id, self.observed_mask = read_provenance(
            structure, self.dataset_dir, csv_name, value_file, adjacency_file
        )
        if self.observed_mask is not None and (
            self.observed_mask.dtype != np.bool_
            or self.observed_mask.shape != (self.time_length, self.num_nodes)
        ):
            raise ValueError("invalid observed_mask.npy shape or type")

        params_file = self.dataset_dir / "normalization_params.json"
        if params_file.is_file():
            params = json.loads(params_file.read_text(encoding="utf-8"))
        elif self.build_id is None and trust_legacy_params:
            # Pickle can execute code. Only accept the caller's own trusted legacy builds.
            params = np.load(self.dataset_dir / "normalization_params.npy", allow_pickle=True).item()
        else:
            raise ValueError("rebuild with JSON parameters or opt in to trusted legacy parameters")
        if not isinstance(params, dict):
            raise ValueError("normalization parameters must be a dictionary")
        if "audit_version" in params and (params["audit_version"] != 1 or self.build_id is None):
            raise ValueError("missing or incompatible audit files")
        self.norm_params = params
        self._configure_normalization(params)
        frame = pd.read_csv(self.dataset_dir / csv_name)
        if len(frame) != self.time_length:
            raise ValueError("timestamp CSV length does not match node_values.npy")
        self.time_index = pd.DatetimeIndex(pd.to_datetime(frame.iloc[:, 0]))
        if (
            self.time_index.hasnans
            or not self.time_index.is_unique
            or not self.time_index.is_monotonic_increasing
        ):
            raise ValueError("timestamps must be finite, unique, and increasing")

        if not (self.time_index[1:] - self.time_index[:-1] == pd.Timedelta(hours=1)).all():
            raise ValueError("time grid must be consecutive hourly timestamps")
        if dataset_name == FINAL and params.get("data_version_id") != SETTINGS[FINAL].version:
            raise ValueError("rebuild the final-match data with the causal261017 preparation script")
        self.raw_csv_file = csv_name
        if list(frame.columns[1:]) != self.node_names:
            raise ValueError("timestamp CSV node order differs from the hierarchy")
        self.raw_values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
        if not np.isfinite(self.raw_values).all() or (self.raw_values < 0).any():
            raise ValueError("expected finite nonnegative raw loads")
        reconstructed = self.raw_values[:, self.bottom_start_idx:] @ self.sum_matrix.T
        if not np.allclose(self.raw_values, reconstructed, rtol=1e-8, atol=1e-6):
            raise ValueError("original-scale loads disagree with sum_matrix")
        if not np.allclose(self.to_original_scale(self.values[:, :, 0].astype(np.float64)),
                           self.raw_values, rtol=1e-5, atol=1e-5):
            raise ValueError("normalized inputs disagree with original-scale loads")

    @staticmethod
    def _targets(values, windows):
        series = np.lib.stride_tricks.sliding_window_view(values, windows.output_length, axis=0)
        return series[np.asarray(windows.starts) + windows.input_length]

    def original_targets(self, windows: WindowDataset) -> np.ndarray:
        """Select original-scale targets, including repairs, in [origin, node, lead] order."""
        return self._targets(self.raw_values, windows)

    def target_mask(self, windows: WindowDataset) -> np.ndarray | None:
        """Select observed flags on the same windows, if available."""
        return None if self.observed_mask is None else self._targets(self.observed_mask, windows)

    def _configure_normalization(self, params: dict) -> None:
        method = params.get("norm_method") or params.get("method")
        if method is None:
            method = "zscore" if "mean" in params and "std" in params else "minmax"
        self.norm_method = str(method).lower()
        self.use_log = bool(
            params.get(
                "use_log",
                params.get("mode") == "log" or "global_min" in params,
            )
        )
        self.log_offset = float(params.get("log_offset", 1.0)) if self.use_log else 0.0
        if self.norm_method == "zscore":
            self.norm_mean = float(params["mean"])
            self.norm_std = float(params["std"]) or 1.0
            self.norm_min = None
            self.norm_max = None
            self.global_min = self.norm_mean
            self.global_max = self.norm_mean + self.norm_std
        else:
            minimum = params.get("min", params.get("global_min"))
            maximum = params.get("max", params.get("global_max"))
            if minimum is None or maximum is None:
                raise KeyError("min-max normalization requires min/max values")
            self.norm_min = float(minimum)
            self.norm_max = float(maximum)
            if self.norm_max <= self.norm_min:
                raise ValueError("normalization maximum must exceed minimum")
            self.norm_mean = None
            self.norm_std = None
            self.global_min = self.norm_min
            self.global_max = self.norm_max

    def to_original_scale(self, normalized: np.ndarray) -> np.ndarray:
        normalized = np.asarray(normalized)
        if self.norm_method == "zscore":
            transformed = normalized * self.norm_std + self.norm_mean
        else:
            transformed = normalized * (self.norm_max - self.norm_min) + self.norm_min
        return np.exp(transformed) - self.log_offset if self.use_log else transformed

    @property
    def training_end(self) -> int:
        expected = int(self.time_length * 0.8)
        frozen = self.norm_params.get("train_T")
        if frozen is not None and int(frozen) != expected:
            raise ValueError(
                f"normalization train_T={frozen} differs from 80% boundary={expected}"
            )
        return expected

    def training_target_values(self, *, original_scale: bool = False) -> np.ndarray:
        values = self.values[: self.training_end, :, 0]
        return self.raw_values[:self.training_end] if original_scale else values

    def make_splits(
        self,
        input_length: int = 168,
        output_length: int = 24,
    ) -> tuple[WindowDataset, WindowDataset, WindowDataset, dict]:
        """Build global stride-1 windows and split by all target timestamps."""
        input_length = int(input_length)
        output_length = int(output_length)
        if input_length < 1 or output_length < 1:
            raise ValueError("input_length and output_length must be positive")
        last_start = self.time_length - input_length - output_length
        if last_start < 0:
            raise ValueError("time series is shorter than one complete window")

        train_end = self.training_end
        validation_end = int(self.time_length * 0.9)
        starts = {"train": [], "validation": [], "test": []}
        dropped = []
        for start in range(last_start + 1):
            first_target = start + input_length
            last_target = first_target + output_length - 1
            if last_target < train_end:
                starts["train"].append(start)
            elif train_end <= first_target and last_target < validation_end:
                starts["validation"].append(start)
            elif validation_end <= first_target and last_target < self.time_length:
                starts["test"].append(start)
            else:
                dropped.append(start)
        if any(not indices for indices in starts.values()):
            raise ValueError("the requested window lengths produce an empty split")

        datasets = {
            name: WindowDataset(
                self.values,
                indices,
                input_length,
                output_length,
                self.time_index,
            )
            for name, indices in starts.items()
        }
        provenance = {
            "version": TARGET_TIMESTAMP_SPLIT_VERSION,
            "input_length": input_length,
            "output_length": output_length,
            "stride": 1,
            "train_end_exclusive": train_end,
            "validation_end_exclusive": validation_end,
            "origins": {name: len(indices) for name, indices in starts.items()},
            "dropped_boundary_origins": len(dropped),
        }
        return (
            datasets["train"],
            datasets["validation"],
            datasets["test"],
            provenance,
        )
