# LAGTCN

Official implementation of **Hierarchical Electricity Load Forecasting: Multi-Graph Sources**.

[中文说明](README_zh-CN.md) · [Data preparation](data_preparation/README.md) · [Model](lagtcn/model.py) · [Reconciliation](lagtcn/reconciliation.py)

LAGTCN forecasts hourly electricity load at every node in a hierarchy. The model uses
the preceding 168 hours to predict the next 24. This repository covers the LAGTCN
graph comparisons and three reconciliation methods.

## Run the example

From a source checkout, use Python 3.10. For CUDA 12.1, substitute
`requirements-cuda121.txt` for `requirements.txt`. The example and tests use synthetic
inputs and need no competition data. The Excel packages enable the archive tests.

```bash
conda create -n lagtcn python=3.10 -y
conda activate lagtcn
python -m pip install -r requirements.txt
python -m examples.forward_pass
python -m pip install openpyxl==3.1.5 xlrd==2.0.1 xlwt==1.3.0
python -m unittest discover -s tests -v
```

The example prints `torch.Size([2, 5, 24])`. Run commands below from the checkout root.

## From raw files to figures

After [downloading the ZIP files](data_preparation/README.md), run this quick CPU
check on GEFCom2012. It builds a separate dataset, fits two graph configurations,
saves forecasts, reconciles H, scores all outputs and renders the available plots.

```bash
python -m lagtcn.experiment --prepare --graphs H H+S+A+D --smoke --device cpu --output-dir runs/check
```

The check uses one epoch and at most eight forecast origins per split. Its results
are for testing only. For the full experiment, prepare all three datasets below,
then run the following command. It fits 99 models with the selected graph controls.

```bash
python -m lagtcn.experiment --datasets GEFCom2012_2level GEFCom2017QualifyingMatch_3level GEFCom2017FinalMatch_4level --graphs all --seeds 42 43 44 --output-dir runs/full
```

Add `--plan-only` to inspect the settings, `--tune` to repeat validation selection,
or `--resume` to reuse finished jobs from the same plan. Each run saves checkpoints,
prediction archives and JSON scores. The experiment directory also contains
`runs.csv`, `summary/` and `report/`. [The workflow guide](WORKFLOW.md) maps all
six figures and two tables to their inputs. Eight comparison models enter via
local forecast files or summary CSVs. Generate blank input files and render a
complete set after filling them in.

```bash
python -m lagtcn.report --templates --output-dir runs/templates
python -m lagtcn.report --inputs runs/templates --output-dir runs/paper --paper
```

## Prepare the data

Choose a dataset and follow its download instructions. Save the original ZIP in
the corresponding `raw/` directory. Run the relevant command below or use the
[notebook](data_preparation/README.md#outputs-and-checks).

| Dataset | Source | Local outputs | Hierarchy | Summing matrix |
| --- | --- | --- | --- | --- |
| GEFCom2012 | [GEFCom2012.zip](data_preparation/GEFCom2012_2level/raw/) | [processed/](data_preparation/GEFCom2012_2level/processed/) | [2 levels](data_preparation/GEFCom2012_2level/hierarchy.csv) | [21 × 20](data_preparation/GEFCom2012_2level/sum_matrix.csv) |
| GEFCom2017 qualifying | [Data.zip](data_preparation/GEFCom2017QualifyingMatch_3level/raw/) | [processed/](data_preparation/GEFCom2017QualifyingMatch_3level/processed/) | [3 levels](data_preparation/GEFCom2017QualifyingMatch_3level/hierarchy.csv) | [15 × 8](data_preparation/GEFCom2017QualifyingMatch_3level/sum_matrix.csv) |
| GEFCom2017 final | [Data.zip](data_preparation/GEFCom2017FinalMatch_4level/raw/) | [processed/](data_preparation/GEFCom2017FinalMatch_4level/processed/) | [4 levels](data_preparation/GEFCom2017FinalMatch_4level/hierarchy.csv) | [158 × 141](data_preparation/GEFCom2017FinalMatch_4level/sum_matrix.csv) |

```bash
python -m data_preparation.prepare --dataset GEFCom2012_2level

python -m pip install openpyxl==3.1.5 xlrd==2.0.1
python -m data_preparation.prepare --dataset GEFCom2017QualifyingMatch_3level
python -m data_preparation.prepare --dataset GEFCom2017FinalMatch_4level
```

Both 2017 datasets use the same download. Pass `--raw path/to/Data.zip` to reuse
a single copy. The builder writes to `data_preparation/<dataset>/processed/`.
Training reads that directory automatically. See [data preparation](data_preparation/README.md)
for the gap handling, regional exports and final-match `causal261017` subset.


## Train and evaluate

The [dataset settings](lagtcn/settings.py) supply the following defaults.
The CLI rejects thresholds, top-k values and similarity overrides for inactive sources.

| Dataset | Width | Learning rate | S threshold | A top-k | D threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| GEFCom2012_2level | 64 | 0.0005 | 0.5 | 16 | 0.6 |
| GEFCom2017QualifyingMatch_3level | 128 | 0.001 | 0.9 | 4 | 0.95 |
| GEFCom2017FinalMatch_4level | 128 | 0.0005 | 0.7 | 96 | 0.5 |

Use `I`, `H`, `HG`, `S`, `A`, `D`, `H+S`, `H+A`, `H+D`, `S+A+D`, `H+S+A+D`.
Repeat the desired configurations with seeds 42, 43 and 44 for the three-seed comparison.

```bash
python -m lagtcn.train --dataset GEFCom2012_2level --graph-mode H --seed 42 --output-dir runs/2012-H-42
python -m lagtcn.train --dataset GEFCom2017QualifyingMatch_3level --graph-mode H+S+A+D --seed 43
python -m lagtcn.train --dataset GEFCom2017FinalMatch_4level --graph-mode H --seed 42
```

- **Inputs.** The split is chronological (80/10/10). All 24 target hours must belong
  to one partition. The preceding input can cross its start. We fit a global z-score
  to log(1 + load) on the training period only. For the patch branch we add the
  within-window standardized series for each node when its population standard
  deviation exceeds 1e-5. The full-window projection, graph inputs and last-value
  residual reference retain the original normalized series.
- **Architecture and training.** Patch length 24, stride 12, two blocks, two hops,
  dropout 0.1 and batch size 128. Adam minimizes original-scale SmoothL1 loss for up to
  150 epochs without gradient clipping. For custom windows, the stride must leave
  no gaps and divide the input length minus the patch length exactly.
  Early stopping uses 20 epochs of patience and the lowest validation loss.
  Use `--deterministic` to request deterministic PyTorch operations.
- **Graph controls.** I passes no messages between distinct nodes. H connects parents
  and children. HG adds sibling and root-to-leaf links. S and D threshold absolute
  similarity on training histories and the current input window respectively.
  A selects neighbors with positive similarity between learned embeddings. S, A and D were tuned
  separately at seed 42 using all-node, full-horizon validation WAPE with sMASE
  breaking exact ties. Combined modes reuse the same values. `--sim-type` sets the
  default for S, A and D (cosine). Override one source with `--static-sim-type`,
  `--adaptive-sim-type` or `--dynamic-sim-type` (`cosine` or `pearson`).
- **Overrides.** Use `--validation-only` with `--static-threshold`, `--adaptive-top-k`
  or `--dynamic-threshold` for a new search. The S and D grid is 0.5, 0.6, 0.7, 0.8,
  0.9, 0.95, 0.99. The A grid is 0, 1, 2, 4, 8, 16, 32, 64, 96, 128 and N−1,
  capped at N−1 and deduplicated, where N is the number of nodes.

Each run needs a fresh output directory. Under the dataset's `output/`, the default
name includes the graph mode, seed, timestamp and unique run ID. It contains
`config.json`, training history,
`best_model.pt`, graph gates, `metrics.json` and validation predictions.
A full run also saves `base_predictions.npz` for test origins.

### Reload a trained model

```python
from lagtcn import load_checkpoint

model = load_checkpoint("runs/2012-H-42/best_model.pt", device="cpu")
```

The loader returns a model in evaluation mode with its normalization, hierarchy
levels, graph settings and required static matrices restored. Pass normalized
windows in `model.node_names` order with shape `[batch, nodes, features, input_steps]`.
Forecasts are in original load units. Older weight-only files lack the metadata
needed for standalone loading.

## Reconcile the test forecasts

The following Bash commands use the first training example. Use the same run's
validation archive and the matching dataset's summing matrix.

```bash
RUN=runs/2012-H-42
S=data_preparation/GEFCom2012_2level/sum_matrix.csv
python -m lagtcn.reconciliation --method bu --base-archive "$RUN/base_predictions.npz" --sum-matrix "$S" --output "$RUN/bu.npz"
python -m lagtcn.reconciliation --method td_fp --base-archive "$RUN/base_predictions.npz" --sum-matrix "$S" --output "$RUN/td_fp.npz"
python -m lagtcn.reconciliation --method mint_shrink --base-archive "$RUN/base_predictions.npz" --validation-archive "$RUN/validation_predictions.npz" --sum-matrix "$S" --output "$RUN/mint_shrink.npz"
```

BU clips negative bottom forecasts. TD-FP allocates the nonnegative system forecast
directly to bottom nodes in proportion to their positive forecasts, using equal shares
if the total is zero. MinT-SHR estimates a separate Ledoit–Wolf covariance for each
lead from validation residuals and solves nonnegative least squares. All methods
rebuild the hierarchy as `y = S b`. The CLI rejects overlapping validation and test
targets. MinT-SHR requires both archives to include the split, run ID and summing
matrix saved by this version. Use fresh output names. Each NPZ has JSON diagnostics and,
for forecasts generated by this version, accuracy scores. The CLI stages both
files and publishes the NPZ last. Use a filesystem that supports hard links.

## Read the scores

[Metrics](lagtcn/metrics.py) use the prepared load CSV in original units. Overall WAPE divides the sum
of absolute errors across all origins, leads and nodes by the sum of absolute loads.
`wape` is a fraction and `wape_pct` is a percentage. sMASE divides each node's MAE by
its training-period lag-24 MAE and averages the ratios equally. The JSON also contains
scores by lead and level (level 0 is the root). Estimate weights on validation only.
Scores include all targets in the prepared series. In GEFCom2012 the June 30, 2008
repair affects 41 of 3,937 test origins. In the final match, one repaired hour
falls in validation and none in test. With a new build, `target_coverage` reports
how many forecast origins and scored targets depend on repairs.
See [masks and sources](data_preparation/README.md#repair-records-and-scores).

[MIT license](LICENSE)
