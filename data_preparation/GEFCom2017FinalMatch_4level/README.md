# GEFCom2017 final-match subset

The study uses the `causal261017` version. [The mapping](hierarchy.csv) specifies
141 retained meters, 14 groups, two control areas and the system total. The total
covers the retained meters. Row order determines the bottom columns of the summing
matrix.

Download the original final-match `load.xlsx` from the
[organizers' release page](https://blog.drhongtao.com/2019/04/gefcom2017-hierarchical-probabilistic-load-forecasting.html).
Put it in `raw/` and run these commands from the repository root after installing the
[core requirements](../../README.md).

```bash
python -m pip install openpyxl==3.1.5
python -m data_preparation.prepare --dataset GEFCom2017FinalMatch_4level --raw raw/load.xlsx
python -m lagtcn.train --dataset GEFCom2017FinalMatch_4level --data-root Data/versions/causal261017 --graph-mode H --seed 42
```

The CLI, the notebook and the original `prepare_causal261017.py` entry point all call
the same builder. Use one of them. A second build needs a fresh output directory.
The default is `Data/versions/causal261017/GEFCom2017FinalMatch_4level`.
Both H and HG are generated during preparation.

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
