# From load data to the manuscript figures

Run the commands from a source checkout with the [Python 3.10 environment](README.md#run-the-example).
Use a new directory under `runs/` for each experiment. Forecasts, inputs, measured
timings and rendered reports stay local. The plotting code contains no fitted scores.

## 1. Build, train and reconcile

Download the [organizer files](data_preparation/README.md) into each dataset's
`raw/` directory. The first example builds a separate copy under the experiment
directory. The second uses the prepared datasets and the published controls.

```bash
python -m lagtcn.experiment --prepare --datasets GEFCom2012_2level --graphs H H+S+A+D --seeds 42 --device cpu --smoke --output-dir runs/check
python -m lagtcn.experiment --datasets GEFCom2012_2level GEFCom2017QualifyingMatch_3level GEFCom2017FinalMatch_4level --graphs all --seeds 42 43 44 --output-dir runs/full
```

| Option | Behaviour |
|---|---|
| `--prepare` | Read original inputs and write `prepared/<dataset>/` inside this experiment. Supply `--raw-root DIR` for ZIPs under `DIR/<dataset>/raw/`. |
| `--data-root DIR` | Use an existing build at `DIR/<dataset>/` or `DIR/<dataset>/processed/` when omitting `--prepare`. |
| `--plan-only` | Print the experiment plan without training or creating files. |
| `--smoke` | Train one epoch on up to eight windows per partition, keeping full training statistics and chronological boundaries. Use for pipeline checks only. |
| `--tune` | Run validation-only trials at seed 42 for active S, A and D sources separately. The lowest all-node 24-hour validation WAPE wins, with sMASE resolving exact ties. Reuse these choices in combined graphs. |
| `--reconcile H` | Apply BU, TD-FP and MinT-SHR to the same H test predictions. Use `all` to process every graph, or `none` for Base only. |
| `--nnls-workers N` | Control CPU workers for large MinT-SHR problems. |
| `--skip-timing` | Omit the batch-one H benchmark and its plot. |
| `--resume` | Repeat the command with this flag to reuse completed jobs with the same plan, device and data. A job interrupted during training starts from epoch one. |

A full plan contains 99 training jobs before optional selection. Use `--device cpu`
or `--device cuda` to choose the execution device. Full runs require substantial
time and disk space. The smoke examples do not estimate paper performance.

### Saved files

- `plan.json` describes the requested experiment. Each `<dataset>/dataset.json`
  identifies the prepared build. `selection/<dataset>/` records
  candidate scores and selected controls when tuning is enabled.
- `runs.csv` indexes the jobs. A typical directory is
  `GEFCom2012_2level/H/seed_42/`. It contains `config.json`, `training.json`,
  `model_metadata.json`, `best_model.pt`, `metrics.json`,
  `validation_predictions.npz` and `base_predictions.npz`.
- Each reconciliation produces a pair such as `bu.npz` and `bu.json`. The JSON
  includes accuracy, coherence, runtime and solver diagnostics. Use a filesystem
  supporting hard links. In this paper TD-FP allocates the nonnegative root
  forecast directly by nonnegative bottom-level shares. MinT-SHR uses a
  Ledoit–Wolf covariance of validation residuals for each lead, with a scaled
  identity target and nonnegative bottom forecasts.
- `timing.json` stores warm-up count, request times and their median. Each timed
  request includes transfer of one window, inference, return to the CPU in load
  units and BU. The full benchmark uses 20 warm-ups and 200 measured requests.
  Compare measurements taken under the same hardware and execution conditions.
- `summary/scores.csv` contains run-level metrics. `overall.csv` gives means,
  sample SDs and counts by dataset, model and method. `summary/` also holds the
  plot inputs below. `report/report.json` lists produced figures and explains
  omissions. Figures use PDF and PNG. Tables use CSV and LaTeX.

## 2. Recompute metrics from saved predictions

```bash
python -m lagtcn.analysis --runs runs/full/runs.csv --output-dir runs/rescored
python -m lagtcn.report --inputs runs/rescored --output-dir runs/redrawn
```

A local manifest has four columns, `dataset,model,seed,run`. Paths in `run` are
relative to the manifest, or absolute. Use one row per dataset, model and seed.
For LAGTCN the model ID is the graph name, including `H`. For comparisons,
add forecasts from the other models with IDs `DLINEAR`, `PATCHTST`, `NHITS`,
`ITRANSFORMER`, `DCRNN`, `MTGNN`, `chronos2` and `timesfm3`. The last two
use the literal seed `frozen`. Supply their existing forecasts in the same
format. This command does not fit external models.

Each external run needs `config.json` with `dataset`, `model`, `seed`, `run_id`
and `base_predictions.npz` with the following non-pickled arrays.

| Field | Contents |
|---|---|
| `predictions`, `true_values` | Original load units, shaped [origins, nodes, 24]. |
| `target_timestamps` | Hourly timestamps [origins, 24]. |
| `node_names`, `level_ids`, `seasonal_scale` | Length N, same node order, zero-based levels, positive training lag-24 scales. |
| `sum_matrix` | N rows, one column per bottom series. |
| `split`, `run_id` | Scalar strings. Use `test` and the matching run ID. |
| `observed_mask`, `build_id` | Supply together for audited inputs. The Boolean mask matches targets and does not filter scores. |

Reuse the exact test arrays (including dtypes, audit mask and build ID) across
models. Store timestamps as `datetime64[s]`.
To include reconciliation, supply `bu.npz`, `td_fp.npz` and `mint_shrink.npz` with
the same fields plus the matching scalar `method`. Use the [reconciliation
CLI](README.md#reconcile-the-test-forecasts) to create these files from Base and
validation archives. For latency supply `timing.json` with `batch_size` equal to 1
and `latency_ms` equal to the measured median BU request time.

## 3. Redraw figures directly from local summaries

```bash
python -m lagtcn.report --templates --output-dir runs/inputs
# Fill the six summary CSVs locally, then run
python -m lagtcn.report --inputs runs/inputs --output-dir runs/paper --paper
```

`--templates` writes only column headers, including an optional `runs.csv` for
the preceding step. `--paper` checks complete dataset, model, lead, level,
method, seed and sample-count coverage. It refuses smoke reports and checks
the 150-epoch limit and patience of 20 when run metadata is available. Without this
flag, the renderer can draw a subset and lists missing inputs. It never fills
gaps with published scores. Use the **order of appearance in the manuscript**.

| Output | Input | Interpretation |
|---|---|---|
| Figure 1 | `architecture.py` | Editable vector schematic. The small tree and curves illustrate the model. |
| Figure 2 | `graphs.csv` | Base score for each graph minus H at the same seed. WAPE differences are percentage points. |
| Figure 3 | `hourly.csv` | All-node Base profiles for leads 1–24 with sample SD across fitted runs. |
| Figure 4 | `paired.csv` | Percentage reductions relative to each baseline, pointwise HAC intervals and Holm-adjusted significance. |
| Figure 5 | `reconciliation.csv` | Mean of paired percentage reductions relative to each model's Base score. Bold marks minimum reconciled error per method. |
| Figure 6 | `timing.csv` | Batch-one median BU latency and full-horizon BU WAPE, averaged across checkpoints. |
| Table 1 | `settings.py` | Calendar spans, hours, hierarchy depths and node counts. |
| Table 2 | `levels.csv` | Full-horizon Base scores at each level. Bold marks the lowest displayed mean. |

Use the dataset IDs from the training command. Write WAPE as a percentage in
`wape_pct`, sMASE as a ratio in `smase`, and percentage reductions in all
gain columns. The lower-case method IDs are `base`, `bu`, `td_fp`, `mint_shrink`.
Level names are `Top`, `Middle` or `Middle 1` and `Middle 2` when present,
and `Bottom`. Use `n` for the number of runs and sample standard deviation
for `*_sd`. Leave SD blank for one run. The complete design has three trained
seeds (42–44), except for two MTGNN runs on GEFCom2017-F and one checkpoint
per frozen model. LaTeX tables use the booktabs and graphicx packages.

The analysis takes differences at paired test origins after averaging the loss
contributions across runs. Each WAPE contribution uses the full-test
denominator. A two-sided Diebold–Mariano test uses Bartlett–Newey–West variance
with lag 23. The 95% interval conditions on the observed mean baseline loss.
Holm adjustment is applied separately within each dataset and metric across
the baselines supplied. The paper uses all eight. `graph_differences.csv`
and `rankings.csv` are exported when their inputs are available.
