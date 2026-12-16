"""Identify a dataset build and verify its local files without requiring the raw archive."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

STRUCTURE = ("hierarchy.csv", "sum_matrix.csv")
AUDIT = ("observed_mask.npy", "imputation_lineage.json", "data_provenance.json")
OUTPUTS = (
    "node_values.npy", "normalization_params.json", "hierarchy_info.json",
    "adj_hierarchy.npy", "adj_HGNN.npy", *AUDIT[:2],
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _build_id(record):
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_provenance(stage, spec, inputs, reader, lineage, matrix):
    """Mark all ancestors of each repaired bottom cell, including the root."""
    mask = np.ones((spec.hours, len(matrix)), dtype=bool)
    for cell in lineage:
        pos, col = cell["position"], cell["node_index"]
        mask[pos, matrix[:, col] != 0] = False
        cell["split"] = ("train" if pos < int(spec.hours * 0.8) else
                         "validation" if pos < int(spec.hours * 0.9) else "test")
    if np.count_nonzero(~mask[:, -matrix.shape[1]:]) != len(lineage):
        raise ValueError("duplicate bottom cell in repair history")
    np.save(stage / AUDIT[0], mask, allow_pickle=False)
    write_json(stage / AUDIT[1], lineage)
    record = {
        "schema": 1, "dataset": stage.name, "data_version_id": spec.version,
        "reader": reader, "inputs": inputs,
        "sha256": {name: sha256(stage / name) for name in (*STRUCTURE, *OUTPUTS, spec.csv_name)},
    }
    write_json(stage / AUDIT[2], {**record, "build_id": _build_id(record)})


def read_provenance(structure, folder, csv_name, value_file, adjacency_file):
    """Verify a complete build, or identify a legacy folder with no audit files."""
    missing = [name for name in AUDIT if not (folder / name).is_file()]
    if len(missing) == len(AUDIT):
        return None, None
    if missing:
        raise ValueError(f"incomplete dataset audit, missing {', '.join(missing)}")
    record = json.loads((folder / AUDIT[2]).read_text(encoding="utf-8"))
    build_id = record.pop("build_id")
    if record["schema"] != 1 or record["dataset"] != structure.name or _build_id(record) != build_id:
        raise ValueError("invalid data_provenance.json or dataset name")
    # Never follow paths supplied by the manifest.
    expected = {*STRUCTURE, *OUTPUTS, csv_name}
    if (set(record["sha256"]) != expected or value_file != "node_values.npy"
            or adjacency_file not in ("adj_hierarchy.npy", "adj_HGNN.npy")):
        raise ValueError("selected files do not match this audited dataset")
    for name in sorted(expected):
        path = (structure if name in STRUCTURE else folder) / name
        if sha256(path) != record["sha256"][name]:
            raise ValueError(f"{name} differs from data_provenance.json")
    mask = np.load(folder / AUDIT[0], allow_pickle=False)
    return build_id, mask
