"""Aggregate a local run manifest without loading all experiments into memory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from .graphs import VALID_GRAPH_MODES
from .metrics import score_forecast
from .reconciliation import METHODS, _load_prediction_archive
from .settings import SETTINGS

FROZEN = ("chronos2", "timesfm3")
MODELS = (*FROZEN, "DLINEAR", "PATCHTST", "NHITS", "ITRANSFORMER", "DCRNN", "MTGNN", "H")
METRICS = ("wape_pct", "smase")
# Plot inputs contain scores only. No source path, forecast or timestamp is required.
SCHEMAS = {
    "graphs": "dataset graph seed wape_pct smase",
    "hourly": "dataset model lead wape_pct wape_pct_sd smase smase_sd n",
    "levels": "dataset model level wape_pct wape_pct_sd smase smase_sd n",
    "paired": "dataset model metric gain_pct ci_low ci_high p_value p_holm n_origins",
    "reconciliation": "dataset model method wape_pct smase gain_wape_pct gain_smase n",
    "timing": "dataset model latency_ms latency_sd bu_wape_pct bu_wape_sd n",
}


def level_names(dataset):
    middle = {2: [], 3: ["Middle"], 4: ["Middle 1", "Middle 2"]}
    return ["Top", *middle[len(SETTINGS[dataset].levels)], "Bottom"]


def origin_losses(truth, forecast, scale):
    """Each column averages to its full-horizon all-node score."""
    errors = np.abs(np.asarray(forecast, dtype=float) - truth).mean(axis=2)
    denominator = np.abs(np.asarray(truth, dtype=float)).mean()
    if denominator <= 0:
        raise ValueError("WAPE requires nonzero observed load")
    return np.column_stack((100 * errors.mean(axis=1) / denominator,
                            (errors / scale).mean(axis=1)))


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    if not np.all((0 <= p) & (p <= 1)):
        raise ValueError("invalid p-value")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def paired_test(reference, proposed, lag=23):
    """Two-sided DM with Bartlett HAC and pointwise conditional 95% interval."""
    reference = np.asarray(reference, dtype=float)
    proposed = np.asarray(proposed, dtype=float)
    if reference.ndim != 1 or reference.shape != proposed.shape or len(reference) <= lag or lag < 0:
        raise ValueError("paired origins must have equal lengths larger than the HAC lag")
    if not np.isfinite([reference, proposed]).all() or reference.mean() <= 0:
        raise ValueError("invalid origin losses or zero baseline")
    diff = reference - proposed
    delta = diff.mean()
    z = diff - delta
    n = len(z)
    variance = z @ z
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * (z[k:] @ z[:-k])
    se = np.sqrt(max(0., variance)) / n
    p = 2 * norm.sf(abs(delta) / se) if se else float(delta == 0)
    gain = 100 * delta / reference.mean()
    half = norm.ppf(.975) * 100 * se / reference.mean()
    return dict(gain_pct=gain, ci_low=gain - half, ci_high=gain + half,
                p_value=p, n_origins=n)


def _pairs(losses):
    rows = []
    for dataset, models in losses.items():
        if "H" not in models or len(models) < 2:
            continue
        means = {key: np.mean(values, axis=0) for key, values in models.items()}
        for i, metric in enumerate(METRICS):
            family = []
            for model in MODELS[:-1]:
                if model in means:
                    result = paired_test(means[model][:, i], means["H"][:, i])
                    family.append(dict(dataset=dataset, model=model, metric=metric, **result))
            for item, adjusted in zip(family, holm([r["p_value"] for r in family])):
                rows.append(dict(**item, p_holm=adjusted))
    return rows


def _fingerprint(archive):
    digest = hashlib.sha256()
    for name in ("node_names", "target_timestamps", "sum_matrix", "true_values",
                 "seasonal_scale", "level_ids", "observed_mask", "build_id"):
        if name in archive:
            a = np.ascontiguousarray(archive[name])
            digest.update(str((name, a.dtype, a.shape)).encode())
            digest.update(a.view(np.uint8))
    return digest.digest()


def _score(archive):
    return score_forecast(archive["true_values"], archive["predictions"], archive["sum_matrix"],
                          archive["seasonal_scale"], archive["level_ids"],
                          observed_mask=archive.get("observed_mask"))


def _method_scores(folder, method, base, signature):
    with np.load(folder / f"{method}.npz", allow_pickle=False) as saved:
        if saved["method"].item() != method or saved["run_id"].item() != base["run_id"].item():
            raise ValueError("reconciliation method or run mismatch")
        if saved["split"].item() != "test" or _fingerprint(saved) != signature:
            raise ValueError("reconciled forecast targets do not match the base run")
        forecast = saved["predictions"]
    if forecast.shape != base["predictions"].shape or forecast.min() < -1e-8:
        raise ValueError("negative or misaligned reconciled forecast")
    score = _score(dict(base, predictions=forecast))
    if score["coherence_max_abs"] > 1e-6:
        raise ValueError("reconciled forecast violates the hierarchy")
    return score


def _extract(row, folder, identities, losses, records):
    dataset, model, seed = row.dataset, row.model, row.seed
    graph = model in VALID_GRAPH_MODES
    if dataset not in SETTINGS or not (graph or model in MODELS):
        raise ValueError(f"unknown dataset or model: {dataset}, {model}")
    if (model in FROZEN and seed != "frozen") or (model not in FROZEN and not seed.isdecimal()):
        raise ValueError("use frozen for a foundation model and an integer seed otherwise")
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (cfg["dataset"], str(cfg["seed"])) != (dataset, seed) or cfg.get("validation_only"):
        raise ValueError(f"incorrect dataset, seed or partition in {folder}")
    if graph and (cfg["model"] != "LAGTCN" or cfg["graph_mode"] != model):
        raise ValueError("graph label does not match LAGTCN run")
    if not graph and cfg["model"] != model:
        raise ValueError("baseline label does not match run")
    file = folder / "base_predictions.npz"
    with np.load(file, allow_pickle=False) as saved:
        matrix = saved["sum_matrix"]
    base = _load_prediction_archive(file, "test", matrix)
    if base["split"].item() != "test" or base["run_id"].item() != cfg["run_id"]:
        raise ValueError("base predictions do not belong to this run")
    if "build_id" in cfg and cfg["build_id"] != (base["build_id"].item() if "build_id" in base else None):
        raise ValueError("base predictions do not match the configured build")
    if base["predictions"].shape[2] != 24:
        raise ValueError("the paper requires a 24-hour forecast horizon")
    signature = _fingerprint(base)
    if identities.setdefault(dataset, signature) != signature:
        raise ValueError(f"unpaired test origins, targets, scales or hierarchy in {dataset}")
    keys = dict(dataset=dataset, model=model, seed=seed)
    training = {}
    if (folder / "training.json").is_file():
        history = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        training = {key: history.get(key) for key in
                    ("best_epoch", "best_validation_loss", "training_seconds")}
    score = _score(base)
    scores = {"base": score}
    if graph:
        records["graphs"].append(dict(dataset=dataset, graph=model, seed=seed,
                                       **{key: score[key] for key in METRICS}))
    if model in MODELS:
        names = level_names(dataset)
        if set(score["by_level"]) != {str(i) for i in range(len(names))}:
            raise ValueError("wrong hierarchy depth")
        for key, group in score["by_level"].items():
            records["levels"].append(dict(**keys, level=names[int(key)], **group))
        for lead, group in score["by_lead"].items():
            records["hourly"].append(dict(**keys, lead=int(lead), **group))
        if not cfg.get("smoke"):
            values = origin_losses(base["true_values"], base["predictions"], base["seasonal_scale"])
            losses.setdefault(dataset, {}).setdefault(model, []).append(values)
    for method in METHODS:
        if (folder / f"{method}.npz").exists():
            scores[method] = _method_scores(folder, method, base, signature)
    for method, item in scores.items():
        fields = {k: v for k, v in item.items() if isinstance(v, (int, float))}
        records["scores"].append(dict(**keys, method=method, run_id=cfg["run_id"],
                                      **training, **fields))
        if model in MODELS:
            for k in METRICS:
                fields["gain_" + k] = 100 * (1 - item[k] / score[k]) if score[k] else np.nan
            records["reconciliation"].append(dict(**keys, method=method, **fields))
    if model in MODELS and "bu" in scores and (folder / "timing.json").is_file():
        timing = json.loads((folder / "timing.json").read_text(encoding="utf-8"))
        if timing.get("run_id", cfg["run_id"]) != cfg["run_id"]:
            raise ValueError("latency measured on a different run")
        if timing["batch_size"] != 1 or not np.isfinite(timing["latency_ms"]) or timing["latency_ms"] <= 0:
            raise ValueError("expected positive batch-one BU latency")
        records["timing"].append(dict(**keys, latency_ms=timing["latency_ms"],
                                      bu_wape_pct=scores["bu"]["wape_pct"]))
    return bool(cfg.get("smoke")), (cfg["epochs"], cfg["patience"]) if graph else None


def _aggregate(records, name):
    frame = pd.DataFrame(records[name])
    if frame.empty or name in ("graphs", "paired"):
        return frame
    group = ["dataset", "model"]
    if name == "timing":
        values = ["latency_ms", "bu_wape_pct"]
        sd = ["latency_sd", "bu_wape_sd"]
    else:
        group.append({"hourly": "lead", "levels": "level", "reconciliation": "method"}[name])
        values, sd = METRICS, ["wape_pct_sd", "smase_sd"]
    by = frame.groupby(group, sort=False)
    result = by[list(values)].mean()
    if name == "reconciliation":
        # First pair each run with its own Base. Then average percentage gains.
        for metric in METRICS:
            result["gain_" + metric] = by["gain_" + metric].mean()
    else:
        result[sd] = by[list(values)].std(ddof=1)
    result["n"] = by.size()
    return result.reset_index()


def rankings(frame):
    rows = []
    for ds, panel in frame.groupby("dataset"):
        scores = panel.pivot(index="model", columns="method", values="wape_pct")
        if len(scores) < 2:
            continue
        for method in METHODS:
            if method not in scores or scores[method].isna().any():
                continue
            rho = spearmanr(scores.base, scores[method]).statistic
            rows.append(dict(dataset=ds, method=method, rho=rho, base_winner=scores.base.idxmin(),
                             reconciled_winner=scores[method].idxmin()))
    return pd.DataFrame(rows)


def summarize(manifest: Path, output: Path):
    jobs = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    keys = ["dataset", "model", "seed"]
    if jobs.empty or jobs.duplicated(keys).any():
        raise ValueError("empty manifest or duplicate dataset/model/seed")
    records = {name: [] for name in (*SCHEMAS, "scores")}
    identities, losses, sample, schedules = {}, {}, set(), set()
    for row in jobs.itertuples(index=False):
        smoke, schedule = _extract(row, manifest.parent / row.run, identities, losses, records)
        sample.add(smoke)
        if schedule is not None:
            schedules.add(schedule)
    if len(sample) != 1:
        raise ValueError("do not mix smoke and full runs")
    records["paired"] = _pairs(losses)
    output.mkdir(exist_ok=True, parents=True)
    scores = pd.DataFrame(records["scores"])
    scores.to_csv(output / "scores.csv", index=False)
    groups = scores.groupby(["dataset", "model", "method"], sort=False)
    overall = groups[list(METRICS)].mean()
    overall[["wape_pct_sd", "smase_sd"]] = groups[list(METRICS)].std(ddof=1)
    overall["n"] = groups.size()
    overall.reset_index().to_csv(output / "overall.csv", index=False)
    for name, columns in SCHEMAS.items():
        table = _aggregate(records, name)
        table.reindex(columns=columns.split()).to_csv(output / f"{name}.csv", index=False)
    meta = {"smoke": sample.pop(), "runs": len(jobs),
            "lagtcn_schedules": [dict(epochs=e, patience=p) for e, p in sorted(schedules)]}
    (output / "summary.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summarize(args.runs, args.output_dir)


if __name__ == "__main__":
    main()
