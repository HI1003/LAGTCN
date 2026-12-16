# Processed data for GEFCom2017 final match

Follow the [download instructions](../raw/README.md), then run this command from the repository root.

```bash
python -m pip install openpyxl==3.1.5
python -m data_preparation.prepare --dataset GEFCom2017FinalMatch_4level
```

The builder writes `load_final_filled.csv` with 61,344 hours and 158 nodes.
It also creates `node_values.npy`, `normalization_params.npy`, `hierarchy_info.json`,
`adj_hierarchy.npy` and `adj_HGNN.npy` here. Training reads these files alongside
the [hierarchy](../hierarchy.csv) and [summing matrix](../sum_matrix.csv).

Use the [notebook](../DataProcessing.ipynb) for the same workflow in Jupyter.
