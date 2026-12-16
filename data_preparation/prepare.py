"""Build the three hourly load datasets from user-supplied files."""
from __future__ import annotations

import argparse
import shutil
import time
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from lagtcn.graphs import (
    hierarchy_levels, load_hierarchy_paths, summing_matrix, write_structural_graphs,
)
from lagtcn.provenance import sha256, write_json, write_provenance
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


def _zone_days(file, bottom, hours):
    keys = ["zone_id", "year", "month", "day"]
    frame = pd.read_csv(file, usecols=[*keys, *hours], thousands=",")
    frame["zone_id"] = frame["zone_id"].astype(str)
    selected = frame.loc[np.isin(frame["zone_id"].to_numpy(), bottom)]
    return selected.set_index(keys, verify_integrity=True)[hours].astype(np.float64)


def _competition_days(source, bottom, hours, repaired=None):
    """Join the published 2012 history and solution, then fill the known 18-hour gap."""
    with ZipFile(source) as archive:
        with archive.open("GEFCOM2012_Data/Load/Load_history.csv") as f:
            history = _zone_days(f, bottom, hours)
        with archive.open("GEFCOM2012_Data/Load/Load_solution.csv") as f:
            solution = _zone_days(f, bottom, hours)
    if len(solution.index.difference(history.index)):
        raise ValueError("solution contains zone-days outside the history")
    aligned = history.reindex(solution.index)
    overlap = aligned.notna() & solution.notna()
    if (overlap & (aligned != solution)).to_numpy().any():
        raise ValueError("conflicting loads in history and solution")
    table = history.fillna(solution)
    # The released solution omits h7..h24 on June 30. Do not fill other gaps.
    for zone in bottom:
        target = (zone, 2008, 6, 30)
        if table.loc[target, hours[6:]].isna().all():
            if repaired is not None:
                repaired.add(zone)
            donors = [(zone, year, 6, 30) for year in range(2004, 2008)]
            table.loc[target, hours[6:]] = table.loc[donors, hours[6:]].mean(skipna=False)
    return table


def load_zones(source, bottom, index, *, lineage=None):
    hours = [f"h{i}" for i in range(1, 25)]
    archive = source.suffix.lower() == ".zip"
    repaired = set()
    if archive:
        frame = _competition_days(source, bottom, hours, repaired)
    else:
        frame = _zone_days(source, bottom, hours)
        # The published gap is known, but a completed table cannot establish its donors.
        repaired.update(bottom)
    frame = frame.reset_index()
    day = pd.to_datetime(frame[["year", "month", "day"]])
    fields = frame[hours].to_numpy(dtype=np.float64)
    stamps = day.repeat(24) + pd.to_timedelta(np.tile(np.arange(24), len(day)), unit="h")
    long = pd.DataFrame({"time": stamps.to_numpy(), "zone": frame["zone_id"].repeat(24).to_numpy(),
                         "load": fields.ravel()})
    hourly = long.pivot(index="time", columns="zone", values="load").sort_index()
    hourly = hourly.reindex(columns=bottom)
    check_hourly(hourly, index, source)
    if lineage is not None:
        for col, node in enumerate(bottom):
            if node not in repaired:
                continue
            for stamp in pd.date_range("2008-06-30 06:00", periods=18, freq="h"):
                donors = [stamp.replace(year=y) for y in range(2004, 2008)] if archive else []
                lineage.append({
                    "node": node, "node_index": col, "timestamp": str(stamp),
                    "position": int(index.get_loc(stamp)),
                    "method": "observed_previous_years_calendar_mean" if archive
                              else "external_completion_unknown",
                    "donor_positions": [int(index.get_loc(t)) for t in donors],
                    "donor_timestamps": [str(t) for t in donors],
                })
    return hourly


def _match_zip(source, match):
    """Read only the specified nested competition ZIP. No archive paths are extracted."""
    with ZipFile(source) as outer:
        return ZipFile(BytesIO(outer.read(f"GEFCom2017 {match} Match.zip")))


def _annual_demand(archive, bottom, index):
    """Combine the 15 qualifying workbooks, matching the regional CSV exports."""
    aliases = {"NEMASSBOST": "NEMA", "SEMASS": "SEMA", "WCMASS": "WCMA"}
    loads = {node: [] for node in bottom}
    for year in range(2003, 2018):
        ext = "xlsx" if year == 2017 else "xls"
        member = f"{year}_smd_hourly.{ext}"
        with pd.ExcelFile(BytesIO(archive.read(member))) as book:
            for node in bottom:
                sheet = node if year < 2016 else aliases.get(node, node)
                frame = book.parse(sheet, usecols=[0, 1, 3])
                cols = ["Date", "Hour", "DEMAND"] if year < 2016 else ["Date", "Hr_End", "RT_Demand"]
                if frame.columns.tolist() != cols:
                    raise ValueError(f"unexpected columns in {member} / {sheet}")
                frame.columns = ["Date", "Hour", "DEMAND"]
                if year >= 2016:
                    # The regional exports rounded nonnegative thousandths to two decimal places, half up.
                    scaled = frame["DEMAND"].to_numpy(dtype=float) * 1000
                    milli = np.rint(scaled)
                    if (scaled < 0).any() or not np.allclose(scaled, milli, rtol=0, atol=1e-6):
                        raise ValueError(f"expected nonnegative thousandths in {member} / {sheet}")
                    frame["DEMAND"] = np.floor((milli + 5) / 10) / 100
                loads[node].append(frame)
    return pd.DataFrame({
        node: _regional_series(pd.concat(frames, ignore_index=True), index, node)
        for node, frames in loads.items()
    }, index=index)


def _regional_series(frame, index, node):
    hour = numeric(frame["Hour"])
    if not (hour.between(1, 24) & (hour % 1 == 0)).all():
        raise ValueError(f"{node}: expected integer Hour in 1..24")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame["Date"]) +
                                   pd.to_timedelta(hour - 1, unit="h"))
    demand = numeric(frame["DEMAND"]).sort_index()
    check_hourly(demand, index, node)
    return demand


def _regional_files(source, bottom):
    files = {}
    for node in bottom:
        paths = [source / f"{node}_hourly.csv"]
        if node == "NH":
            paths.append(source / "NH_huorly.csv")
        found = [p for p in paths if p.is_file()]
        if len(found) != 1:
            raise ValueError(f"provide exactly one file for {node}: {paths}")
        files[node] = found[0]
    return files


def load_qualifying(source, bottom, index, *, files=None):
    if source.is_file() and source.suffix.lower() == ".zip":
        with _match_zip(source, "Qualifying") as archive:
            return _annual_demand(archive, bottom, index)
    loads = {}
    for node, path in (files or _regional_files(source, bottom)).items():
        frame = pd.read_csv(path, usecols=["Date", "Hour", "DEMAND"], low_memory=False)
        loads[node] = _regional_series(frame, index, node)
    return pd.DataFrame(loads, index=index)


def _read_inputs(dataset, source, bottom, index):
    regional = None
    if source.suffix.lower() == ".zip" and not source.is_dir():
        reader = "competition_zip"
    elif dataset == QUALIFYING:
        regional = _regional_files(source, bottom)
        reader = "regional_csv"
    else:
        reader = "completed_daily_csv" if dataset == LOAD_2012 else "final_workbook"
    files = list(regional.values()) if regional else [source]
    inputs = {p.name: sha256(p) for p in files}
    print(f"{dataset} using {reader}: {', '.join(inputs)}", flush=True)
    lineage = []
    if dataset == LOAD_2012:
        frame = load_zones(source, bottom, index, lineage=lineage)
    elif dataset == QUALIFYING:
        frame = load_qualifying(source, bottom, index, files=regional)
    elif reader == "competition_zip":
        with _match_zip(source, "Final") as archive:
            frame = load_final(BytesIO(archive.read("load.xlsx")), bottom, index, lineage=lineage)
    else:
        frame = load_final(source, bottom, index, lineage=lineage)
    if any(sha256(p) != inputs[p.name] for p in files):
        raise ValueError("source changed during preparation")
    return frame, inputs, reader, lineage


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


def _publish_new_build(stage: Path, destination: Path):
    """Retry brief Windows access or sharing errors when publishing a fresh directory."""
    for attempt in range(4):
        if destination.exists():
            raise FileExistsError(destination)
        try:
            stage.rename(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 3:
                raise
            time.sleep(0.1 * 2**attempt)


def prepare_dataset(dataset: str, source: Path | None = None, *, output: Path | None = None) -> Path:
    """Build beside the shared mapping, or create a separate self-contained dataset."""
    spec = SETTINGS[dataset]
    folder = Path(__file__).resolve().parent / dataset
    if source is None:
        archive = folder / "raw" / ("GEFCom2012.zip" if dataset == LOAD_2012 else "Data.zip")
        source = archive if archive.is_file() else folder / "raw" / spec.raw_name
    source = Path(source)
    destination = Path(output) if output is not None else folder / "processed"
    local = destination.resolve() == (folder / "processed").resolve()
    if destination.exists() and (
        not local or not destination.is_dir()
        or any(p.name != "README.md" for p in destination.iterdir())
    ):
        raise FileExistsError(f"{destination} contains an existing build. Choose a fresh --output.")
    if not local and destination.name != dataset:
        raise ValueError(f"--output must end in the dataset directory name {dataset}")
    hierarchy = folder / "hierarchy.csv"
    matrix_file = folder / "sum_matrix.csv"
    paths, nodes = load_hierarchy_paths(hierarchy)
    matrix = summing_matrix(paths, nodes)
    if not np.array_equal(np.loadtxt(matrix_file, delimiter=",", ndmin=2), matrix):
        raise ValueError(f"{matrix_file} disagrees with hierarchy.csv")
    levels = hierarchy_levels(paths)
    if tuple(map(len, levels)) != spec.levels:
        raise ValueError(f"unexpected hierarchy for {dataset}")
    bottom = levels[-1]
    index = pd.date_range(spec.first_day, periods=spec.hours, freq="h")
    frame, inputs, reader, lineage = _read_inputs(dataset, source, bottom, index)
    check_hourly(frame, index, dataset)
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
    with TemporaryDirectory(dir=destination.parent, prefix=".prepare-") as tmp:
        stage = Path(tmp) / dataset
        stage.mkdir()
        shutil.copyfile(hierarchy, stage / "hierarchy.csv")
        write_json(stage / "hierarchy_info.json", metadata)
        shutil.copyfile(matrix_file, stage / "sum_matrix.csv")
        pd.DataFrame(values, index=index, columns=nodes).to_csv(
            stage / spec.csv_name, index_label="timestamp"
        )
        np.save(stage / "node_values.npy", normalized)
        write_json(stage / "normalization_params.json", {**params, "audit_version": 1})
        write_structural_graphs(stage)
        write_provenance(stage, spec, inputs, reader, lineage, matrix)
        if local:
            # Keep the published README and the single pair of structure files.
            destination.mkdir(exist_ok=True)
            with ExitStack() as rollback:
                for item in stage.iterdir():
                    if item.name in {"hierarchy.csv", "sum_matrix.csv"}:
                        continue
                    target = destination / item.name
                    with item.open("rb") as src, target.open("xb") as dest:
                        rollback.callback(target.unlink, missing_ok=True)
                        shutil.copyfileobj(src, dest)
                rollback.pop_all()
        else:
            _publish_new_build(stage, destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SETTINGS)
    parser.add_argument("--raw", type=Path, help="Path to the organizer ZIP or an alternative input")
    parser.add_argument("--output", type=Path, help="New dataset directory including its dataset name")
    args = parser.parse_args()
    print(prepare_dataset(args.dataset, args.raw, output=args.output))
