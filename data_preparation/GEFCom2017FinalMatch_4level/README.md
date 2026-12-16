# GEFCom2017 final-match subset

The study uses the `causal261017` version. [The mapping](hierarchy.csv) specifies
141 retained meters, 14 groups, two control areas and the system total. The total
covers the retained meters. Row order determines the bottom columns of the summing
matrix.

Follow the [download instructions](raw/README.md). From the repository root, install
the [core requirements](../../README.md), then run the following commands.

```bash
python -m pip install openpyxl==3.1.5
python -m data_preparation.prepare --dataset GEFCom2017FinalMatch_4level
python -m lagtcn.train --dataset GEFCom2017FinalMatch_4level --graph-mode H --seed 42
```

The CLI and the [notebook](DataProcessing.ipynb) write to [processed/](processed/README.md).
The [summing matrix](sum_matrix.csv) follows the same node order as the mapping.

The first sheet must contain `meter_id`, `date` and `h1` through `h24` (h1 is 00:00).
The builder uses a naive hourly grid from January 2005 through December 2011, with
61,344 timestamps and 158 nodes. Seven hours are missing across the retained meters
(987 cells). The fill uses the mean of earlier observations for the same calendar
month, day and hour. If none are available it tries the observed value 168 hours earlier,
then 24 hours earlier. All donors precede their targets by at least 24 hours. The
test period must be fully observed.

The builder aggregates the repaired bottom series before applying log(1 + load)
and standardizing with the global mean and standard deviation of the first 80% of hours.
The resulting `load_final_filled.csv` is an output. No second normalization step is needed.
