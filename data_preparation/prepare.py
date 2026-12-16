"""Build the three hourly load datasets from user-supplied files."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from lagtcn.graphs import (
    hierarchy_levels, load_hierarchy_paths, summing_matrix, write_structural_graphs,
)
from lagtcn.settings import FINAL, LOAD_2012, QUALIFYING, SETTINGS
from .GEFCom2017FinalMatch_4level.causal_data import VERSION as CAUSAL_VERSION
from .GEFCom2017FinalMatch_4level.prepare_causal261017 import load_final


def numeric(series: pd.Series) -> pd.Series:
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.replace(",", "", regex=False)
    return pd.to_numeric(series, errors="raise")


def check_hourly(frame, index, source):
    if not frame.index.equals(index):
        missing = index.difference(frame.index)
        raise ValueError(f"{source}: expected {len(index)} unique consecutive hours, "
                         f"missing {list(missing[:3])}, duplicates={frame.index.has_duplicates}")
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{source}: expected finite, nonnegative loads")


def load_zones(source, bottom, index):
    hours = [f"h{i}" for i in range(1, 25)]
    frame = pd.read_csv(source, usecols=["zone_id", "year", "month", "day", *hours])
    frame["zone_id"] = frame["zone_id"].astype(str)
    frame = frame.loc[frame["zone_id"].isin(bottom)].copy()
    day = pd.to_datetime(frame[["year", "month", "day"]])
    fields = frame[hours].apply(numeric).to_numpy(dtype=np.float64)
    stamps = day.repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(day)), unit="h")
    long = pd.DataFrame({"time": stamps.to_numpy(), "zone": frame["zone_id"].repeat(24).to_numpy(),
                         "load": fields.ravel()})
    hourly = long.pivot(index="time", columns="zone", values="load").sort_index()
    hourly = hourly.reindex(columns=bottom)
    check_hourly(hourly, index, source)
    return hourly


def load_qualifying(source, bottom, index):
    loads = {}
    for node in bottom:
        paths = [source / f"{node}_hourly.csv"]
        if node == "NH":
            paths.append(source / "NH_huorly.csv")
        found = [p for p in paths if p.is_file()]
        if len(found) != 1:
            raise ValueError(f"provide exactly one file for {node}: {paths}")
        frame = pd.read_csv(found[0], usecols=["Date", "Hour", "DEMAND"], low_memory=False)
        hour = numeric(frame["Hour"])
        if not (hour.between(1, 24) & (hour % 1 == 0)).all():
            raise ValueError(f"{node}: expected integer Hour in 1..24")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame["Date"]) +
                                       pd.to_timedelta(hour - 1, unit="h"))
        demand = numeric(frame["DEMAND"]).sort_index()
        check_hourly(demand, index, node)
        loads[node] = demand
    return pd.DataFrame(loads, index=index)


def normalize_train_only(values):
    """Fit one mean and standard deviation on log1p loads in the training prefix."""
    end = int(len(values) * 0.8)
    logged = np.log1p(values)
    mean, std = float(logged[:end].mean()), float(logged[:end].std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError("degenerate training normalization")
    params = dict(use_log=True, log_offset=1.0, data_space="log", norm_method="zscore",
                  method="zscore", mean=mean, std=std, train_ratio=0.8, train_T=end,
                  total_T=len(values))
    return ((logged - mean) / std).astype(np.float32)[..., None], params


def prepare_dataset(dataset: str, source: Path, *, output: Path | None = None) -> Path:
    spec = SETTINGS[dataset]
    destination = Path(output) if output is not None else spec.root / dataset
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Choose a fresh --output directory.")
    hierarchy = Path(__file__).resolve().parent / dataset / "hierarchy.csv"
    paths, nodes = load_hierarchy_paths(hierarchy)
    levels = hierarchy_levels(paths)
    if tuple(map(len, levels)) != spec.levels:
        raise ValueError(f"unexpected hierarchy for {dataset}")
    bottom = levels[-1]
    index = pd.date_range(spec.first_day, periods=spec.hours, freq="h")
    reader = {LOAD_2012: load_zones, QUALIFYING: load_qualifying, FINAL: load_final}[dataset]
    frame = reader(Path(source), bottom, index)
    check_hourly(frame, index, dataset)
    matrix = summing_matrix(paths, nodes)
    values = frame[bottom].to_numpy(dtype=np.float64) @ matrix.T
    # Preserve the aggregation order and column layout used to fit the models.
    if dataset == QUALIFYING:
        values[:, 0] = values[:, 1:1 + len(levels[1])].sum(axis=1)
    if dataset != FINAL:
        values = np.asfortranarray(values)
    normalized, params = normalize_train_only(values)
    params["data_version_id"] = spec.version
    if dataset == FINAL:
        params["data_protocol_version"] = CAUSAL_VERSION
    positions = {name: i for i, name in enumerate(nodes)}
    middle = [[positions[name] for name in level] for level in levels[1:-1]]
    start = len(nodes) - len(bottom)
    metadata = {
        "node_order": nodes, "top_nodes": levels[0], "mid_nodes": nodes[1:start],
        "bottom_nodes": bottom, "middle_levels": middle,
        "num_total_nodes": len(nodes), "num_top_nodes": 1, "num_mid_nodes": start - 1,
        "bottom_start_idx": start, "num_bottom_nodes": len(bottom),
        "mid_to_bottom_indices": [(start + np.flatnonzero(row)).tolist()
                                  for row in matrix[1:start]],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish all inputs together only after graph validation succeeds.
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / dataset
        stage.mkdir()
        shutil.copyfile(hierarchy, stage / "hierarchy.csv")
        (stage / "hierarchy_info.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                   encoding="utf-8")
        np.savetxt(stage / "sum_matrix.csv", matrix, fmt="%d", delimiter=",")
        pd.DataFrame(values, index=index, columns=nodes).to_csv(
            stage / spec.csv_name, index_label="timestamp"
        )
        np.save(stage / "node_values.npy", normalized)
        np.save(stage / "normalization_params.npy", params)
        write_structural_graphs(stage)
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SETTINGS)
    parser.add_argument("--raw", required=True, type=Path, help="Input file or directory of regional CSVs")
    parser.add_argument("--output", type=Path, help="New dataset directory including its dataset name")
    args = parser.parse_args()
    print(prepare_dataset(args.dataset, args.raw, output=args.output))
