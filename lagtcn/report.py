"""Render numerical summaries, or write empty CSV input templates for the paper."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import figures
from .analysis import FROZEN, METRICS, MODELS, SCHEMAS, holm, level_names, rankings
from .architecture import architecture
from .figures import DATASETS, METRIC_NAMES, NAMES
from .graphs import VALID_GRAPH_MODES
from .reconciliation import METHODS
from .settings import FINAL, SETTINGS

KEYS = {
    "graphs": ["dataset", "graph", "seed"], "hourly": ["dataset", "model", "lead"],
    "levels": ["dataset", "model", "level"], "paired": ["dataset", "model", "metric"],
    "reconciliation": ["dataset", "model", "method"], "timing": ["dataset", "model"],
}


def templates(folder):
    folder.mkdir(parents=True, exist_ok=False)
    for name, columns in SCHEMAS.items():
        pd.DataFrame(columns=columns.split()).to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame(columns=["dataset", "model", "seed", "run"]).to_csv(folder / "runs.csv", index=False)


def _expected(name):
    if name == "levels":
        return {(ds, m, level) for ds in SETTINGS for m in MODELS for level in level_names(ds)}
    axes = {
        "graphs": (VALID_GRAPH_MODES, (42, 43, 44)), "hourly": (MODELS, range(1, 25)),
        "paired": (MODELS[:-1], METRICS), "reconciliation": (MODELS, ("base", *METHODS)),
        "timing": (MODELS,),
    }
    return set(itertools.product(SETTINGS, *axes[name]))


def _read(folder, name, paper):
    path = folder / f"{name}.csv"
    columns = SCHEMAS[name].split()
    if not path.exists() and not paper:
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, usecols=columns)
    if frame.empty and not paper:
        return frame
    keys = KEYS[name]
    if frame.duplicated(keys).any() or frame[keys].isna().any().any():
        raise ValueError(f"missing or duplicate key in {name}")
    if not set(frame.dataset) <= set(DATASETS):
        raise ValueError(f"unknown dataset in {name}")
    if "model" in frame and not set(frame.model) <= set(MODELS):
        raise ValueError(f"unknown model in {name}")
    if name == "graphs" and not set(frame.graph) <= VALID_GRAPH_MODES:
        raise ValueError("unknown graph")
    if name == "levels" and any(r.level not in level_names(r.dataset) for r in frame.itertuples()):
        raise ValueError("unknown hierarchy level")
    if name == "hourly" and any(set(g.lead) != set(range(1, 25))
                                for _, g in frame.groupby(["dataset", "model"])):
        raise ValueError("hourly profiles require leads 1 through 24")
    if name == "reconciliation":
        if not set(frame.method) <= {"base", *METHODS}:
            raise ValueError("unknown reconciliation method")
        for _, group in frame.groupby(["dataset", "model"]):
            if "base" not in set(group.method) or group.n.nunique() != 1:
                raise ValueError("each reconciliation needs matching Base runs")
    if name == "paired":
        if "H" in set(frame.model) or not set(frame.metric) <= set(METRICS):
            raise ValueError("invalid paired baseline or metric")
        if ((frame.ci_low > frame.gain_pct) | (frame.gain_pct > frame.ci_high)).any():
            raise ValueError("invalid confidence interval")
        for r in frame.itertuples():
            hours = SETTINGS[r.dataset].hours
            if r.n_origins < 24 or r.n_origins % 1 or (paper and r.n_origins != hours - int(.9*hours) - 23):
                raise ValueError(f"wrong number of paired origins for {r.dataset}")
        for _, group in frame.groupby(["dataset", "metric"]):
            if not np.allclose(holm(group.p_value), group.p_holm, atol=1e-10, rtol=1e-7):
                raise ValueError("inconsistent Holm adjustment")
    if paper:
        actual = set(frame[keys].itertuples(index=False, name=None))
        if actual != _expected(name):
            raise ValueError(f"{name}: keys do not match the complete paper design")
    if "n" in frame:
        if (frame.n < 1).any() or (frame.n % 1 != 0).any():
            raise ValueError(f"invalid run count in {name}")
        if paper:
            for r in frame.itertuples():
                expected = 1 if r.model in FROZEN else (2 if r.dataset == FINAL and r.model == "MTGNN" else 3)
                if r.n != expected:
                    raise ValueError(f"wrong run count in {name} for {r.dataset}, {r.model}")
    for col in set(columns) - {"dataset", "model", "method", "graph", "metric", "level"}:
        values = pd.to_numeric(frame[col], errors="raise")
        if col.endswith("_sd"):
            values = values[(frame.n > 1) | values.notna()]
        if not np.isfinite(values).all():
            raise ValueError(f"missing or non-finite value in {name}.{col}")
        if col in METRICS or col.endswith("_sd"):
            if (values < 0).any():
                raise ValueError(f"negative score or deviation in {name}.{col}")
    if name == "timing" and ((frame.latency_ms <= 0) | (frame.bu_wape_pct <= 0)).any():
        raise ValueError("log-scale timing plot requires positive time and BU errors")
    return frame


def _tex(path, header, rows, *, groups=False):
    n = len(header)
    body = [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "r"*(n-1) + "}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        if groups and isinstance(row, str):
            body.append(r"\multicolumn{" + str(n) + r"}{l}{\textit{" + row + r"}} \\")
        else:
            body.append(" & ".join(row) + r" \\")
    body.extend([r"\bottomrule", r"\end{tabular}%", "}"])
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def _tables(output, levels):
    summary = []
    for ds, spec in SETTINGS.items():
        start = pd.Timestamp(spec.first_day)
        end = start + pd.Timedelta(hours=spec.hours-1)
        label = DATASETS[ds] + (" (subset)" if ds == FINAL else "")
        summary.append([label, start.strftime("%b. %Y") + "--" + end.strftime("%b. %Y"),
                        f"{spec.hours:,}", str(len(spec.levels)), " / ".join(map(str, spec.levels))])
    header = ["Dataset", "Period used", "Time steps", "Levels", "Nodes by level"]
    pd.DataFrame(summary, columns=header).to_csv(output / "table1_datasets.csv", index=False)
    _tex(output / "table1_datasets.tex", header, summary)
    if levels.empty:
        return
    models = figures._models(levels)
    levels.to_csv(output / "table2_levels.csv", index=False)
    rows = []
    for key in METRICS:
        rows.append(METRIC_NAMES[key] + (r" (\%)" if key == "wape_pct" else ""))
        for ds in DATASETS:
            panel = levels[levels.dataset == ds]
            if panel.empty:
                continue
            rows.append(DATASETS[ds])
            for level in level_names(ds):
                frame = panel[panel.level == level].set_index("model")
                if frame.empty:
                    continue
                shown = {m: f"{v:.3f}" for m, v in frame[key].items()}
                best = min(map(float, shown.values()))
                cells = [level]
                for m in models:
                    if m not in frame.index:
                        cells.append("--")
                        continue
                    val = shown[m]
                    if float(val) == best:
                        val = r"\mathbf{" + val + "}"
                    if frame.loc[m, "n"] > 1:
                        val += r"\!\pm\!" + f"{frame.loc[m, key + '_sd']:.3f}"
                    cells.append("$" + val + "$")
                rows.append(cells)
    _tex(output / "table2_levels.tex", ["Level", *(NAMES[m] for m in models)], rows, groups=True)


def render(inputs: Path, output: Path, *, paper=False):
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    source = inputs / "summary.json"
    meta = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
    if paper and meta.get("smoke"):
        raise ValueError("smoke results cannot represent a paper run")
    if paper and "lagtcn_schedules" in meta and meta["lagtcn_schedules"] != [dict(epochs=150, patience=20)]:
        raise ValueError("paper runs require an epoch limit of 150 and patience of 20")
    if not inputs.is_dir():
        raise FileNotFoundError(inputs)
    data = {name: _read(inputs, name, paper) for name in SCHEMAS}
    if not any(len(frame) for frame in data.values()):
        raise ValueError("no numerical inputs found")
    output.mkdir(parents=True, exist_ok=True)
    _tables(output, data["levels"])
    jobs = [("figure1_architecture", architecture, None)]
    skipped = {}
    paired = figures.graph_differences(data["graphs"])
    if len(paired):
        paired.to_csv(output / "graph_differences.csv", index=False)
    changes = data["reconciliation"]
    if len(changes):
        ranks = rankings(changes)
        if len(ranks):
            ranks.to_csv(output / "rankings.csv", index=False)
        changes = changes[changes.method != "base"]
    for name, plot, frame, reason in [
        ("figure2_graph_differences", figures.graph_plot, paired, "H and another graph at the same seed"),
        ("figure3_lead_profiles", figures.profiles, data["hourly"], "hourly Base scores"),
        ("figure4_significance", figures.forest, data["paired"], "paired H and baseline origin losses"),
        ("figure5_reconciliation", figures.heatmap, changes, "reconciled forecasts with Base"),
        ("figure6_latency", figures.latency, data["timing"], "batch-one timing and BU scores"),
    ]:
        if frame.empty:
            skipped[name] = reason
            if any((output / f"{name}.{ext}").exists() for ext in ("png", "pdf")):
                raise ValueError(f"existing {name} has no current inputs. Use a fresh report directory.")
        else:
            jobs.append((name, plot, frame))
    with plt.rc_context({"font.size": 9.4, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 10, "pdf.fonttype": 42, "axes.axisbelow": True}):
        for name, plot, frame in jobs:
            fig = plot() if frame is None else plot(frame)
            try:
                if meta.get("smoke") and frame is not None:
                    fig.text(.01, .004, "SMOKE TEST  /  limited origins", fontsize=7, color="#9D401A")
                for ext in ("pdf", "png"):
                    fig.savefig(output / f"{name}.{ext}", dpi=220, bbox_inches="tight", pad_inches=.1)
            finally:
                plt.close(fig)
    index = dict(smoke=bool(meta.get("smoke")), full_design=paper,
                 figures=[job[0] for job in jobs], skipped=skipped,
                 tables=["table1_datasets"] + (["table2_levels"] if len(data["levels"]) else []),
                 input_rows={key: len(value) for key, value in data.items()})
    (output / "report.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    for name, need in skipped.items():
        print(f"Skipped {name}: requires {need}")
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paper", action="store_true", help="Require the complete manuscript design")
    parser.add_argument("--templates", action="store_true", help="Write empty CSV templates only")
    args = parser.parse_args(argv)
    if args.templates:
        if args.inputs or args.paper:
            parser.error("templates do not accept --inputs or --paper")
        templates(args.output_dir)
        return
    if not args.inputs:
        parser.error("--inputs is required for plotting")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    index = render(args.inputs, args.output_dir, paper=args.paper)
    print(f"Rendered {len(index['figures'])} figures in {args.output_dir}")


if __name__ == "__main__":
    main()
