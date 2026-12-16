"""From organizer files or prepared data to forecasts, scores and local reports."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import torch

from . import train
from .data import HierarchicalLoadDataset
from .graphs import VALID_GRAPH_MODES, normalize_graph_mode
from .model import load_checkpoint
from .provenance import STRUCTURE, read_provenance, sha256
from .reconciliation import METHODS, main as reconcile, reconcile_bu
from .settings import LOAD_2012, SETTINGS, dataset_paths

FLAGS = {"S": "--static-threshold", "A": "--adaptive-top-k", "D": "--dynamic-threshold"}
THRESHOLDS = (.5, .6, .7, .8, .9, .95, .99)


def candidates(source, nodes):
    if source == "A":
        counts = (0, 1, 2, 4, 8, 16, 32, 64, 96, 128, nodes - 1)
        return sorted({min(k, nodes - 1) for k in counts})
    return THRESHOLDS


def select_control(rows):
    """Rank full-horizon all-node validation scores, retaining grid order on a tie."""
    if not all(np.isfinite([row["wape_pct"], row["smase"]]).all() for row in rows):
        raise ValueError("non-finite validation score")
    return min(rows, key=lambda row: (row["wape_pct"], row["smase"]))["value"]


def _write(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def _bind_data(root, dataset, prepared):
    """Validate the published build before allowing any completed job to be reused."""
    structure, folder = dataset_paths(dataset)
    csv_name = SETTINGS[dataset.name].csv_name
    build_id, _ = read_provenance(structure, folder, csv_name, "node_values.npy", "adj_hierarchy.npy")
    identity = {"build_id": build_id}
    if build_id is None:
        if prepared:
            raise ValueError(f"incomplete prepared dataset in {dataset}")
        files = (*STRUCTURE, csv_name, "node_values.npy", "normalization_params.json",
                 "hierarchy_info.json", "adj_hierarchy.npy", "adj_HGNN.npy")
        identity["sha256"] = {k: sha256((structure if k in STRUCTURE else folder) / k) for k in files}
    record = root / dataset.name / "dataset.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"dataset changed since the original run: {dataset}")
    else:
        record.parent.mkdir(parents=True, exist_ok=True)
        _write(record, identity)
    return build_id


def _fit(folder, common, graph, seed, build_id, flags=(), *, validation=False):
    """Only reuse a finished run inside an identical experiment plan."""
    options = [*common, "--graph-mode", graph, "--seed", str(seed), *flags]
    if validation:
        options.append("--validation-only")
    expected = train._parse_args(options)
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent, prefix=".fit-") as tmp:
            stage = Path(tmp) / "job"
            train.main([*options, "--output-dir", str(stage)])
            stage.rename(folder)
    required = ["config.json", "metrics.json", "training.json", "model_metadata.json",
                "best_model.pt", "validation_predictions.npz"]
    if not validation:
        required.append("base_predictions.npz")
    if not all((folder / f).is_file() for f in required):
        raise RuntimeError(f"Incomplete run {folder}. Move it aside before --resume.")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    fields = ("dataset", "graph_mode", "seed", "validation_only", "smoke", "epochs", "batch_size",
              "device", "hidden_dim", "learning_rate", "static_threshold", "adaptive_top_k",
              "dynamic_threshold")
    if cfg["build_id"] != build_id or any(cfg[k] != getattr(expected, k) for k in fields):
        raise ValueError(f"run configuration disagrees with plan in {folder}")
    return cfg


def _tune(folder, common, dataset, sources, build_id):
    chosen = {}
    for source, flag in FLAGS.items():
        if source not in sources:
            continue
        rows = []
        for value in candidates(source, sum(SETTINGS[dataset].levels)):
            trial = folder / source / str(value)
            _fit(trial, common, source, 42, build_id, [flag, str(value)], validation=True)
            score = json.loads((trial / "metrics.json").read_text(encoding="utf-8"))["validation"]
            rows.append(dict(value=value, wape_pct=score["wape_pct"], smase=score["smase"]))
        chosen[source] = select_control(rows)
        _write(folder / f"{source}.json", dict(candidates=rows, selected=chosen[source]))
    return chosen


def _benchmark(folder, dataset, device, smoke, run_id):
    """Time one request including transfers, inverse transform and CPU BU."""
    model = load_checkpoint(folder / "best_model.pt", device).eval()
    data = HierarchicalLoadDataset(dataset)
    test = data.make_splits(model.num_timesteps_in, model.output_dim)[2]
    warmup, repeats = (2, 5) if smoke else (20, 200)
    elapsed = []
    with torch.inference_mode():
        for i in range(warmup + repeats):
            window = test[i % len(test)][0]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            x = window.unsqueeze(0).to(device=device, dtype=torch.float32)
            forecast = model(x).cpu().numpy()
            coherent, _ = reconcile_bu(forecast, data.sum_matrix)
            if not np.isfinite(coherent).all():
                raise FloatingPointError("invalid BU output during timing")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ms = (time.perf_counter() - start) * 1000
            if i >= warmup:
                elapsed.append(ms)
    _write(folder / "timing.json", dict(
        latency_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)),
        requests_ms=elapsed, warmup=warmup,
        run_id=run_id, batch_size=1, device=str(device), threads=torch.get_num_threads(),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
    ))


def _postprocess(folder, dataset, workers, run_id):
    for method in METHODS:
        result = folder / f"{method}.npz"
        report = result.with_suffix(".json")
        if report.is_file():
            info = json.loads(report.read_text(encoding="utf-8"))
            if info["run_id"] != run_id or info["method"] != method:
                raise ValueError(f"unrelated diagnostic file: {report}")
            if result.is_file():
                continue
            # Reconciliation publishes JSON first. Preserve an interrupted report.
            report.rename(folder / f"{method}.interrupted-{uuid4().hex}.json")
        elif result.exists():
            raise ValueError(f"forecast without diagnostics, inspect before resuming: {result}")
        args = ["--base-archive", str(folder / "base_predictions.npz"),
                "--sum-matrix", str(dataset / "sum_matrix.csv"),
                "--method", method, "--output", str(result), "--nnls-workers", str(workers)]
        if method == "mint_shrink":
            args.extend(["--validation-archive", str(folder / "validation_predictions.npz")])
        reconcile(args)


def _plan(args):
    graphs = (sorted(VALID_GRAPH_MODES) if args.graphs == ["all"] else
              [normalize_graph_mode(g) for g in args.graphs])
    for values in (graphs, args.datasets, args.seeds):
        if len(values) != len(set(values)):
            raise ValueError("duplicate graph, dataset or seed")
    return dict(
        datasets=args.datasets, graphs=graphs, seeds=args.seeds,
        data_root=str(args.data_root.resolve()), raw_root=str(args.raw_root.resolve()) if args.raw_root else None,
        prepare=args.prepare, tune=args.tune, smoke=args.smoke, epochs=1 if args.smoke else args.epochs,
        batch_size=min(8, args.batch_size) if args.smoke else args.batch_size, device=args.device,
        reconcile=args.reconcile, timing="H" in graphs and args.reconcile != "none" and not args.skip_timing,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=SETTINGS, default=[LOAD_2012])
    parser.add_argument("--graphs", nargs="+", default=["H"], help="Graph names or all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--prepare", action="store_true", help="Build each dataset inside the new run")
    parser.add_argument("--raw-root", type=Path, help="Parent of <dataset>/raw/<competition ZIP>")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--tune", action="store_true", help="Repeat validation-only graph selection")
    parser.add_argument("--reconcile", choices=["H", "all", "none"], default="H")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--nnls-workers", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--smoke", action="store_true", help="One epoch, up to 8 origins per split")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed jobs from the same plan")
    args = parser.parse_args(argv)
    if args.raw_root and not args.prepare:
        parser.error("--raw-root requires --prepare")
    if args.prepare and args.data_root:
        parser.error("use either --prepare or --data-root")
    args.data_root = args.data_root or Path("data_preparation")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("seeds must be unsigned 32-bit integers")
    if args.tune and args.smoke:
        parser.error("use the full validation partition for --tune")
    if min(args.nnls_workers, args.epochs, args.batch_size) < 1:
        parser.error("workers, epochs and batch size must be positive")
    try:
        plan = _plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    root = args.output_dir
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    device = train._resolve_device(args.device)
    plan["device"] = str(device)
    if args.resume:
        if json.loads((root / "plan.json").read_text(encoding="utf-8")) != plan:
            raise ValueError("--resume requires the original plan")
    else:
        root.mkdir(parents=True, exist_ok=False)
        _write(root / "plan.json", plan)
    data_root = root / "prepared" if args.prepare else args.data_root
    entries = []
    for dataset in plan["datasets"]:
        ds = data_root / dataset
        if args.prepare and not ds.exists():
            from data_preparation.prepare import prepare_dataset
            raw = None
            if args.raw_root:
                name = "GEFCom2012.zip" if dataset == LOAD_2012 else "Data.zip"
                raw = args.raw_root / dataset / "raw" / name
            prepare_dataset(dataset, raw, output=ds)
        build_id = _bind_data(root, ds, args.prepare)
        common = ["--dataset", dataset, "--data-root", str(data_root),
                  "--device", str(device), "--epochs", str(plan["epochs"]),
                  "--batch-size", str(plan["batch_size"])]
        if args.smoke:
            common.append("--smoke")
        sources = {s for graph in plan["graphs"] for s in graph.split("+")}
        selected = (_tune(root / "selection" / dataset, common, dataset, sources, build_id)
                    if args.tune else {})
        for graph in plan["graphs"]:
            flags = [item for s in graph.split("+") if s in selected
                     for item in (FLAGS[s], str(selected[s]))]
            for seed in plan["seeds"]:
                folder = root / dataset / graph / f"seed_{seed}"
                cfg = _fit(folder, common, graph, seed, build_id, flags)
                if args.reconcile in (graph, "all"):
                    _postprocess(folder, ds, args.nnls_workers, cfg["run_id"])
                if graph == "H" and plan["timing"] and not (folder / "timing.json").exists():
                    _benchmark(folder, ds, device, args.smoke, cfg["run_id"])
                entries.append([dataset, graph, seed, folder.relative_to(root).as_posix()])
                with TemporaryDirectory(dir=root) as tmp:
                    manifest = Path(tmp) / "runs.csv"
                    with manifest.open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["dataset", "model", "seed", "run"])
                        writer.writerows(entries)
                    manifest.replace(root / "runs.csv")
    from .analysis import summarize
    from .report import render
    summarize(root / "runs.csv", root / "summary")
    render(root / "summary", root / "report")
    print(f"Results: {root.resolve()}")


if __name__ == "__main__":
    main()
