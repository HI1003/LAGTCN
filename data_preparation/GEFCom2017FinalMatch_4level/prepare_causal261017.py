"""Rebuild the GEFCom2017 final-match subset from the organizers' load.xlsx."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from causal_data import causal_fill, normalize_train_only

HERE = Path(__file__).resolve().parent
DATASET = "GEFCom2017FinalMatch_4level"
LEVELS = ["Top", "Middle1", "Middle2", "Bottom"]
HOURS = [f"h{hour}" for hour in range(1, 25)]
INDEX = pd.date_range("2005-01-01", "2011-12-31 23:00", freq="h")


def prepare(workbook, destination):
    hierarchy_path = HERE / "hierarchy.csv"
    hierarchy = pd.read_csv(hierarchy_path, dtype=str, keep_default_na=False)
    groups = [hierarchy[level].drop_duplicates().tolist() for level in LEVELS]
    if list(map(len, groups)) != [1, 2, 14, 141] or len(hierarchy) != 141:
        raise ValueError("The retained-meter mapping does not match causal261017.")
    bottom = groups[-1]
    nodes = [node for level in groups for node in level]

    loads = pd.read_excel(workbook, usecols=["meter_id", "date", *HOURS])
    loads["meter_id"] = loads["meter_id"].astype(str)
    loads = loads.loc[loads["meter_id"].isin(bottom)]
    loads = loads.melt(id_vars=["meter_id", "date"], value_vars=HOURS, var_name="hour")
    loads["timestamp"] = pd.to_datetime(loads["date"]) + pd.to_timedelta(
        loads["hour"].str[1:].astype(int) - 1, unit="h"
    )
    raw = loads.pivot(index="timestamp", columns="meter_id", values="value")
    raw = raw.reindex(index=INDEX, columns=bottom)
    filled, _, lineage = causal_fill(raw)
    if len(lineage) != 987 or max(row["position"] for row in lineage) >= int(0.9 * len(INDEX)):
        raise ValueError("The supplied workbook does not match the frozen missing-data pattern.")

    matrix = np.vstack([
        hierarchy[level].to_numpy() == node
        for level, names in zip(LEVELS, groups)
        for node in names
    ]).astype(np.int64)
    all_loads = filled.to_numpy() @ matrix.T
    normalized, parameters = normalize_train_only(all_loads)
    parameters["data_version_id"] = "causal261017"
    positions = {node: index for index, node in enumerate(nodes)}
    middle = groups[1] + groups[2]
    metadata = {
        "num_total_nodes": len(nodes),
        "num_bottom_nodes": len(bottom),
        "bottom_start_idx": len(nodes) - len(bottom),
        "num_mid_nodes": len(middle),
        "num_top_nodes": len(groups[0]),
        "middle_levels": [[positions[node] for node in level] for level in groups[1:3]],
        "top_nodes": groups[0],
        "mid_nodes": middle,
        "bottom_nodes": bottom,
        "node_order": nodes,
        "mid_to_bottom_indices": [
            [positions[bottom[i]] for i in np.flatnonzero(matrix[positions[node]])]
            for node in middle
        ],
    }

    destination.mkdir(parents=True)
    (destination / "hierarchy.csv").write_bytes(hierarchy_path.read_bytes())
    (destination / "hierarchy_info.json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savetxt(destination / "sum_matrix.csv", matrix, fmt="%d", delimiter=",")
    pd.DataFrame(all_loads, index=INDEX, columns=nodes).to_csv(
        destination / "load_final_filled.csv", index_label="timestamp"
    )
    np.save(destination / "node_values.npy", normalized)
    np.save(destination / "normalization_params.npy", parameters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Original load.xlsx from the final match")
    parser.add_argument("--output", type=Path, default=Path("Data/versions/causal261017") / DATASET)
    args = parser.parse_args()
    prepare(args.workbook, args.output)
