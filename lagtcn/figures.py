"""The five quantitative plots in manuscript order."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from .analysis import METRICS, MODELS
from .reconciliation import METHODS
from .settings import SETTINGS

DATASETS = dict(zip(SETTINGS, ("GEFCom2012", "GEFCom2017-Q", "GEFCom2017-F")))
NAMES = dict(zip(MODELS, ("Chronos-2", "TimesFM 3.0", "DLinear", "PatchTST", "N-HiTS",
                          "iTransformer", "DCRNN-H", "MTGNN", "LAGTCN-H")))
COLORS = dict(zip(MODELS, ("#795180", "#866510", "#0072B2", "#E69F00", "#009E73",
                           "#CC79A7", "#D55E00", "#56B4E9", "#111111")))
STYLE = dict(zip(MODELS, ("-.", ":", "-", "--", "-.", ":", "--", "-.", "-")))
MARKER = dict(zip(MODELS, ("X", "h", "o", "s", "^", "D", "v", "P", "*")))
GRAPH_ORDER = ("I", "HG", "S", "A", "D", "S+A+D", "H+S", "H+A", "H+D", "H+S+A+D")
METHOD_NAMES = dict(zip(METHODS, ("BU", "TD-FP", "MinT-SHR")))
METRIC_NAMES = dict(zip(METRICS, ("WAPE", "sMASE")))


def _panels(frame, rows=2, height=5.8, **kwargs):
    datasets = [d for d in DATASETS if d in set(frame.dataset)]
    fig, axes = plt.subplots(rows, len(datasets), squeeze=False, **kwargs,
                             figsize=(max(5.9, 3.4 * len(datasets) + .5), height))
    for j, ds in enumerate(datasets):
        axes[0, j].set_title(f"({chr(97+j)}) {DATASETS[ds]}", fontweight="bold", pad=10)
    return fig, axes, datasets


def _models(df):
    return [m for m in MODELS if m in set(df.model)]


def _legend(fig, handles, count=5):
    # Matplotlib fills columns before rows.
    n = min(count, len(handles))
    handles = [handle for i in range(n) for handle in handles[i::n]]
    fig.legend(handles=handles, ncol=n, loc="lower center", frameon=False,
               bbox_to_anchor=(.5, .025), columnspacing=1.25, fontsize=8.6)


def graph_differences(scores):
    keys = ["dataset", "seed"]
    base = scores[scores.graph == "H"][keys + list(METRICS)]
    paired = scores[scores.graph != "H"].merge(base, on=keys, how="inner",
                                              suffixes=("", "_H"), validate="many_to_one")
    if len(paired) and len(paired) != (scores.graph != "H").sum():
        raise ValueError("each graph comparison needs H for the same dataset and seed")
    for metric in METRICS:
        paired[metric + "_minus_H"] = paired[metric] - paired[metric + "_H"]
    return paired


def graph_plot(paired):
    fig, axes, datasets = _panels(paired, height=6.8, sharex="row", sharey=True)
    order = [g for g in GRAPH_ORDER if g in set(paired.graph)]
    for j, ds in enumerate(datasets):
        panel = paired[paired.dataset == ds]
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            ax.axvline(0, color="#3C5266", lw=.85)
            if "I" in order:
                ax.axhspan(-.5, .5, color="#EFF4F7", zorder=-1)
            if "H+S" in order:
                ax.axhline(order.index("H+S")-.5, lw=.7, color="#AAC6D7")
            for row, graph in enumerate(order):
                vals = panel.loc[panel.graph == graph, metric + "_minus_H"].to_numpy()
                if not len(vals):
                    continue
                color = "#0072B2" if vals.mean() < 0 else "#BA4B0D"
                ax.hlines(row, vals.min(), vals.max(), color=color, lw=.9)
                ax.scatter(vals, row + np.linspace(-.18, .18, len(vals)) if len(vals) > 1 else [row],
                           facecolors="white", edgecolors="#38516B", linewidths=.8, s=17)
                ax.scatter(vals.mean(), row, marker="D", color=color, s=22, zorder=4)
            ax.set_yticks(range(len(order)), order)
            ax.set_ylim(len(order)-.45, -.55)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="x", alpha=.24)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.margins(x=.1)
    fig.subplots_adjust(left=.14, right=.975, bottom=.17, top=.92, wspace=.19, hspace=.43)
    for y, title in [(.537, "WAPE difference vs H (percentage points)"),
                     (.108, "sMASE difference vs H")]:
        fig.text(.55, y, title, ha="center")
    _legend(fig, [Line2D([], [], ls="", marker="o", mfc="white", mec="#38516B", label="Individual seeds"),
                  Line2D([], [], marker="D", color="#343434", label="Mean and seed range")])
    return fig


def profiles(hourly):
    fig, axes, datasets = _panels(hourly, height=6)
    for j, ds in enumerate(datasets):
        panel = hourly[hourly.dataset == ds]
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            log = panel[metric].min() > 0
            for model in _models(panel):
                line = panel[panel.model == model].sort_values("lead")
                x = line.lead.to_numpy()
                y = line[metric].to_numpy()
                sd = line[metric + "_sd"].fillna(0).to_numpy()
                color = COLORS[model]
                ax.plot(x, y, color=color, ls=STYLE[model], lw=2 if model == "H" else 1.2)
                lower = np.maximum(y - sd, panel[metric].min() / 2 if log else 0)
                ax.fill_between(x, lower, y + sd, color=color, alpha=.085, lw=0)
                ax.scatter(x[[0, 5, 23]], y[[0, 5, 23]], s=9, color=color)
            if log:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=12))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks([1, 6, 12, 18, 24])
            ax.grid(axis="y", alpha=.3)
            if j == 0:
                ax.set_ylabel(["WAPE (%)", "sMASE"][i] + (" (log scale)" if log else ""))
    fig.subplots_adjust(left=.115, right=.985, bottom=.23, top=.92, wspace=.29, hspace=.32)
    fig.text(.54, .15, "Forecast hour", ha="center")
    _legend(fig, [Line2D([], [], color=COLORS[m], ls=STYLE[m], label=NAMES[m])
                  for m in _models(hourly)], 5 if len(datasets) > 1 else 3)
    return fig


def forest(pairs):
    fig, axes, datasets = _panels(pairs, height=6, sharex="row", sharey=True)
    models = _models(pairs)
    for j, ds in enumerate(datasets):
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            ax.axvline(0, color=".2", lw=.9)
            panel = pairs[(pairs.dataset == ds) & (pairs.metric == metric)]
            for r in panel.itertuples():
                y = models.index(r.model)
                color = COLORS[r.model]
                ax.hlines(y, r.ci_low, r.ci_high, color=color, lw=1.45)
                ax.plot([r.ci_low, r.ci_high], [y, y], "|", color=color, ms=6)
                ax.plot(r.gain_pct, y, "o", color=color, mfc=color if r.p_holm < .05 else "white")
            ax.set_yticks(range(len(models)), [NAMES[m] for m in models])
            ax.set_ylim(len(models)-.5, -.5)
            ax.grid(axis="x", alpha=.3)
    fig.subplots_adjust(left=.19, right=.975, bottom=.175, top=.92, wspace=.23, hspace=.49)
    for y, title in [(.53, "WAPE reduction (%)"), (.105, "sMASE reduction (%)")]:
        fig.text(.565, y, title, ha="center")
    _legend(fig, [Line2D([], [], ls="", marker="o", mec=".3", mfc=c,
                         label=f"Holm-adjusted p {sign} 0.05")
                  for c, sign in [(".3", "<"), ("white", "≥")]])
    return fig


def heatmap(changes):
    fig, axes, datasets = _panels(changes, height=6.4 if len(_models(changes)) > 4 else 4.3)
    models = _models(changes)
    methods = [k for k in METHODS if k in set(changes.method)]
    vals = changes[["gain_" + key for key in METRICS]].to_numpy()
    limit = max(32., 2 ** np.ceil(np.log2(max(abs(vals).max(), 1.))))
    norm = SymLogNorm(2, vmin=-limit, vmax=limit, base=2)
    cmap = LinearSegmentedColormap.from_list("gain", ["#E69F00", "#F7F7F7", "#0072B2"])
    for j, ds in enumerate(datasets):
        panel = changes[changes.dataset == ds]
        for i, key in enumerate(METRICS):
            ax = axes[i, j]
            values = panel.pivot(index="model", columns="method", values="gain_" + key)
            values = values.reindex(index=models, columns=methods)
            scores = panel.pivot(index="model", columns="method", values=key).reindex_like(values)
            im = ax.imshow(values.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
            for a, model in enumerate(models):
                for b, method in enumerate(methods):
                    v = values.iloc[a, b]
                    best = scores.iloc[a, b] == scores[method].min()
                    ax.text(b, a, f"{v:+.1f}" if pd.notna(v) else "–", ha="center", va="center",
                            color="white" if v > limit*.55 else "#151E29",
                            fontsize=9, fontweight="bold" if best else "normal")
            ax.set_xticks(range(len(methods)), [METHOD_NAMES[k] for k in methods])
            ax.tick_params(top=False, labeltop=i == 0, bottom=False, labelbottom=False, length=0)
            ax.set_yticks(range(len(models)), [NAMES[k] for k in models])
            ax.tick_params(labelleft=j == 0)
            if j == 0:
                ax.set_ylabel(METRIC_NAMES[key], weight="bold")
    fig.subplots_adjust(left=.177, right=.983, bottom=.22, top=.83, hspace=.11, wspace=.13)
    ticks = [-limit, -8, -2, 0, 2, 8, limit]
    bar = fig.colorbar(im, cax=fig.add_axes([.24, .092, .56, .026]),
                       orientation="horizontal", ticks=ticks, format="%g")
    bar.set_label("Paired error reduction vs Base (%)   ·   symmetric log scale")
    bar.ax.xaxis.set_label_position("top")
    return fig


def latency(timing):
    fig, axes, datasets = _panels(timing, rows=1, height=4.5, sharex=True)
    for j, ds in enumerate(datasets):
        ax = axes[0, j]
        for r in timing[timing.dataset == ds].itertuples():
            ax.errorbar(r.latency_ms, r.bu_wape_pct, xerr=r.latency_sd if r.n > 1 else None,
                        yerr=r.bu_wape_sd if r.n > 1 else None, fmt=MARKER[r.model],
                        ms=7, color=COLORS[r.model], capsize=2.4, lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        panel = timing[timing.dataset == ds]
        y, sd = panel.bu_wape_pct, panel.bu_wape_sd.fillna(0)
        lo, hi = (y-sd).min(), (y+sd).max()
        if hi < 1.12 * lo:
            lo, hi = lo*.94, hi*1.06
        lo = max(lo, y.min()*.2)
        ax.set_ylim(lo*.97, hi*1.03)
        ax.set_yticks(np.geomspace(lo, hi, 4))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
        ax.grid(alpha=.3)
    # A single checkpoint or tightly clustered runs can fall between all decade ticks.
    x, sd = timing.latency_ms, timing.latency_sd.fillna(0)
    lo, hi = max((x-sd).min(), x.min()*.1), (x+sd).max()
    if hi < 5 * lo:
        lo, hi = lo*.88, hi*1.12
        axes[0, 0].set_xlim(lo*.98, hi*1.02)
        axes[0, 0].set_xticks(np.geomspace(lo, hi, 4))
        axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3g}"))
    axes[0, 0].set_ylabel("24-hour BU WAPE (%)")
    fig.subplots_adjust(left=.11, right=.98, top=.88, bottom=.35, wspace=.32)
    fig.text(.53, .215, "Time per BU forecast (ms)", ha="center")
    _legend(fig, [Line2D([], [], marker=MARKER[m], ls="", label=NAMES[m], color=COLORS[m])
                  for m in _models(timing)], 5 if len(datasets) > 1 else 3)
    return fig
