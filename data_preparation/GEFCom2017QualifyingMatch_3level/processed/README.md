# Processed data for GEFCom2017 qualifying match

Follow the [download instructions](../raw/README.md), then run this command from the repository root.

```bash
python -m pip install openpyxl==3.1.5 xlrd==2.0.1
python -m data_preparation.prepare --dataset GEFCom2017QualifyingMatch_3level
```

The builder writes `GEFCom2017QualifyingMatchDemand.csv` with 130,080 hours and 15 nodes.
It also creates `node_values.npy`, `normalization_params.json`, `hierarchy_info.json`,
`adj_hierarchy.npy` and `adj_HGNN.npy`. The [audit files](../../README.md#repair-records-and-scores)
are `observed_mask.npy`, `imputation_lineage.json` and `data_provenance.json`.
Training reads the build alongside
the [hierarchy](../hierarchy.csv) and [summing matrix](../sum_matrix.csv).

Use the [notebook](../DataProcessing.ipynb) for the same workflow in Jupyter.
