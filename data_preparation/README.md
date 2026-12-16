# Preparing the hourly load series

Use a checkout of this repository and run the commands from its root. Keep inputs under
`raw/` and outputs under `Data/`. Only the hierarchy mappings are distributed here.
Obtain the load data from the providers under their terms.

| Dataset | First and last day (inclusive) | Hours | Nodes by level | Test origins |
| --- | --- | ---: | --- | ---: |
| [GEFCom2012](GEFCom2012_2level/hierarchy.csv) | 2004-01-01 to 2008-07-07 | 39,600 | 1 / 20 | 3,937 |
| [GEFCom2017 qualifying](GEFCom2017QualifyingMatch_3level/hierarchy.csv) | 2003-03-01 to 2017-12-31 | 130,080 | 1 / 6 / 8 | 12,985 |
| [GEFCom2017 final subset](GEFCom2017FinalMatch_4level/README.md) | 2005-01-01 to 2011-12-31 | 61,344 | 1 / 2 / 14 / 141 | 6,112 |

## GEFCom2012

See the [organizer's guide to the load data](https://blog.drhongtao.com/2016/07/gefcom2012-load-forecasting-data.html).
Use a completed daily-by-zone table named `raw/Load_GEFCom2012.csv`. It must contain
`zone_id,year,month,day,h1,...,h24` for zones 1 through 20, one row per zone and day.
Hour 1 is midnight. The builder computes zone 21 as their sum. The competition training
file has gaps. The organizer also documents missing June 30 hours in the solution.
You need a complete series covering the dates above. This code does not guess missing
observations or reconstruct this input from the competition split.

```bash
python -m data_preparation.prepare --dataset GEFCom2012_2level --raw raw/Load_GEFCom2012.csv
```

## GEFCom2017 qualifying match

The [organizer's instructions](https://blog.drhongtao.com/2016/10/instructions-for-gefcom2017-qualifying-match.html)
identify the ISO New England annual SMD Hourly Data workbooks. Use the regional sheets
through December 2017. Combine years for each region, preserving the hourly index and
the observed demand. Export `Date`, `Hour` and `DEMAND` as CSV columns. Use unambiguous
calendar dates (e.g. `2003-03-01`) and integer hours 1 through 24.

Place eight files in `raw/regions/`. Each has the form `<region>_hourly.csv` with
region CT, ME, NH, RI, VT, NEMASSBOST, SEMASS or WCMASS. The historical NH spelling
`NH_huorly.csv` is also accepted. Supply exactly one NH file. Each file must cover
the same complete hourly grid. Check duplicate or missing hours in the source export
before running the builder. No timezone conversion or interpolation is applied.

```bash
python -m data_preparation.prepare --dataset GEFCom2017QualifyingMatch_3level --raw raw/regions
```

The middle nodes CT, ME, NH, RI and VT have one child each. We suffix the middle names
with `_mid` to preserve both hierarchy levels. MASS_mid groups the three Massachusetts
regions. ISONE is the sum of the six middle nodes.

## GEFCom2017 final match

Follow the [final subset instructions](GEFCom2017FinalMatch_4level/README.md) to build
`causal261017` directly from `raw/load.xlsx`. This step also builds both graphs.

## Outputs and checks

All three notebooks call [the same builder](prepare.py) as the CLI. Use either interface.
For Jupyter, install and register the kernel from the activated Python 3.10 environment.
For the final match install `openpyxl==3.1.5` in this environment too.

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name lagtcn --display-name "Python (LAGTCN)"
```

Open the notebook in Jupyter and select **Python (LAGTCN)**. Set the input and
destination in the first code cell. A build requires a new destination.
To keep a previous build, pass `--output other_root/<dataset>` and use
`--data-root other_root` when training.

- The two shallower hierarchies are written under `Data/<dataset>`. The final subset
  uses `Data/versions/causal261017/GEFCom2017FinalMatch_4level`.
- Each output contains the original-scale timestamped CSV, `hierarchy.csv`,
  `hierarchy_info.json`, `sum_matrix.csv`, `node_values.npy`, `normalization_params.npy`,
  `adj_hierarchy.npy` and `adj_HGNN.npy`.
- Each row of the mapping is a complete path in bottom-node order. The summing matrix
  has shape (21, 20), (15, 8) or (158, 141) and ends with an identity block.
- Input tensors have shape (hours, nodes, 1). A single mean and population standard
  deviation are fitted on log(1 + load) across all nodes in the first 80% of hours.
  Targets for reported accuracy use original-scale observations from the CSV.
- To rebuild the graph files separately, run `python -m lagtcn.graphs` with the
  prepared dataset directory as its argument. This replaces both adjacency files.

[Training and reconciliation](../README.md) · [中文说明](../README_zh-CN.md)
