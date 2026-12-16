# Preparing hourly electricity load data

Use Python 3.10 and the [project environment](../README.md). Choose a dataset,
open its download instructions and save the original ZIP in its `raw/` directory.
Run commands from the repository root. The builder and notebooks require a source
checkout. The `prepare` extra installs the Excel readers used by these scripts.

| Dataset | Dates (inclusive) | Hours | Nodes by level | Test origins | Download | Local build |
| --- | --- | ---: | --- | ---: | --- | --- |
| [GEFCom2012](GEFCom2012_2level/) | 2004-01-01 to 2008-07-07 | 39,600 | 1 / 20 | 3,937 | [raw/](GEFCom2012_2level/raw/) | [processed/](GEFCom2012_2level/processed/) |
| [GEFCom2017 qualifying](GEFCom2017QualifyingMatch_3level/) | 2003-03-01 to 2017-12-31 | 130,080 | 1 / 6 / 8 | 12,985 | [raw/](GEFCom2017QualifyingMatch_3level/raw/) | [processed/](GEFCom2017QualifyingMatch_3level/processed/) |
| [GEFCom2017 final](GEFCom2017FinalMatch_4level/) | 2005-01-01 to 2011-12-31 | 61,344 | 1 / 2 / 14 / 141 | 6,112 | [raw/](GEFCom2017FinalMatch_4level/raw/) | [processed/](GEFCom2017FinalMatch_4level/processed/) |

```text
data_preparation/<dataset>/
├── raw/                   Download instructions and local inputs
├── processed/             Build instructions and local training files
├── hierarchy.csv          One path per bottom node
├── sum_matrix.csv         All nodes by bottom nodes
└── DataProcessing.ipynb   Notebook interface
```

## Run the builder

```bash
python -m data_preparation.prepare --dataset GEFCom2012_2level

python -m pip install openpyxl==3.1.5 xlrd==2.0.1
python -m data_preparation.prepare --dataset GEFCom2017QualifyingMatch_3level
python -m data_preparation.prepare --dataset GEFCom2017FinalMatch_4level
```

The two 2017 commands can share one download. Add `--raw path/to/Data.zip` to
both commands to read the same file from another location. In `raw/`, the named
ZIP takes precedence over alternative files. The builder prints the selected
reader and filenames. Pass `--raw` to select a particular archive, completed
daily CSV, directory of regional CSVs or final workbook.

Keep separate builds outside the checkout. Pass `--output ../builds/<dataset>`
with the exact dataset directory name, then train with `--data-root ../builds`.
Existing builds are preserved. Keep raw and processed files local.

## Dataset details

- **GEFCom2012.** The builder joins the history and solution for zones 1–20.
  For h7–h24 on June 30, 2008, the solution lacks all 20 zones. We use the
  same zone and hour on June 30 of 2004–2007 and average these four loads.
  This reconstructs 360 test-period values. A completed daily table named
  `Load_GEFCom2012.csv` with columns `zone_id,year,month,day,h1,...,h24`
  is also accepted. Hour 1 starts at midnight. Zone 21 is the system total.
- **GEFCom2017 qualifying.** The middle nodes CT, ME, NH, RI and VT each have one
  child. The suffix `_mid` distinguishes each middle node from its child.
  MASS_mid groups the three Massachusetts zones. ISONE sums the six middle nodes.
- **GEFCom2017 final.** The [causal261017 subset](GEFCom2017FinalMatch_4level/README.md)
  uses a 141-meter mapping. The builder also accepts the original `load.xlsx`
  extracted from the final-match ZIP.

### Regional CSVs

The qualifying builder also accepts eight regional files in `raw/` instead
of the archive. Use `<region>_hourly.csv` for CT, ME, NH, RI, VT, NEMASSBOST,
SEMASS and WCMASS. The historical spelling `NH_huorly.csv` is supported. Supply
one NH file. Use columns `Date`, `Hour` (1–24) and `DEMAND`, with one row for
every hour in the date range above. The original workbooks label the load
column `RT_Demand` from 2016. The regional exports round it to two decimal
places with ties rounded up. The ZIP reader checks that the source values have
at most three decimal places before applying the same rule.

## Outputs and checks

The [builder](prepare.py) checks the published summing matrix against the node
paths before reading the loads. Rows follow hierarchy levels from the root down.
Columns follow the bottom-node order of `hierarchy.csv`. The last rows form an
identity matrix. The three shapes are 21 × 20, 15 × 8 and 158 × 141.

A new build writes nine files in `processed/`.

| File | Use |
| --- | --- |
| Timestamped load CSV | All nodes in original units, used for scoring |
| `node_values.npy` | Model inputs shaped (hours, nodes, 1) |
| `normalization_params.json` | Global mean and population standard deviation of log(1 + load) fitted on the first 80% of hours |
| `hierarchy_info.json` | Node order, levels and bottom indices |
| `adj_hierarchy.npy` | Parent–child graph H |
| `adj_HGNN.npy` | Enhanced graph HG |
| `observed_mask.npy` | Boolean flags by hour and node in CSV order |
| `imputation_lineage.json` | Bottom cells affected, split, method and donor times |
| `data_provenance.json` | Input type, filenames, SHA-256 hashes and build ID |

The training loader reads the matching `processed/` directory automatically.
To rebuild only the two graphs, run `python -m lagtcn.graphs data_preparation/<dataset>`.
The command replaces both adjacency files. For an audited build, the regenerated
files must match the saved hashes. New builds use JSON normalization parameters.
To load your own trusted legacy `normalization_params.npy`, explicitly pass
`--trust-legacy-params` to training or `trust_legacy_params=True` to the loader.
Loading pickled parameters can execute code. Legacy builds lack repair coverage.

For Jupyter, register the activated Python environment, select **Python (LAGTCN)**
and run the corresponding notebook once. The notebook and CLI perform the same build.

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name lagtcn --display-name "Python (LAGTCN)"
```

## Repair records and scores

A false flag in `observed_mask.npy` marks a repaired bottom cell or any aggregate
that contains it. A true flag means the builder knows of no repair in the supplied
inputs. It cannot detect undocumented changes made upstream. The lineage file
uses zero-based hour positions and bottom-column indices. Each record includes a
timestamp, node name, split, method and the positions and times of contributing
observations. For a completed 2012 CSV, the known gap is marked
`external_completion_unknown` with empty donor lists.

| Competition ZIP | Bottom cells marked | Affected hours by target split |
| --- | ---: | --- |
| GEFCom2012 | 360 | 18 test hours |
| GEFCom2017 qualifying | 0 | None |
| GEFCom2017 final | 987 | 6 training hours and 1 validation hour |

Training, validation, reconciliation and scoring retain all prepared values.
For GEFCom2012 the 18 hours affect 378 distinct hour–node pairs including the
root. With 24 leads and stride 1, these pairs occur in 9,072 of 1,984,248 test
targets across 41 of 3,937 origins. Each occurrence counts separately.

For new builds, `metrics.json` and reconciliation diagnostics include
`target_coverage`. It counts `flagged_cells` out of `total_cells` across origins,
nodes and leads, and `flagged_origins` out of `total_origins` with at least one
flagged target. It does not count repairs confined to the input window.
Each prediction archive carries its aligned `observed_mask` and the `build_id`
also stored in `config.json` and each split of `metrics.json`.

The build ID is a SHA-256 digest of the manifest fields, including the reader,
source file hashes, hierarchy, summing matrix and generated file hashes. The
loader checks the prepared files and both structure files without needing the
raw inputs. Changing a source ZIP or using alternative inputs can change the ID
even when model inputs match. MinT-SHR checks that both archives use the same build.

[Training and reconciliation](../README.md) · [中文说明](../README_zh-CN.md)
