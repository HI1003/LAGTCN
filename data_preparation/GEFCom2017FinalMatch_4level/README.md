# GEFCom2017 final-match subset

The paper uses the `causal261017` version of a subset of the final-match load workbook. [`hierarchy.csv`](hierarchy.csv) lists the exact 141 retained meters, their 14 groups, two control areas and the system total. The system total is the sum of the retained meters. The mapping order defines the rows and bottom-level columns of the summing matrix.

1. Obtain the original final-match `load.xlsx` from the [competition organizers' release page](https://blog.drhongtao.com/2019/04/gefcom2017-hierarchical-probabilistic-load-forecasting.html).
2. From the repository root, run the commands below. The builder writes the timestamped load CSV, hierarchy metadata, summing matrix and normalized training inputs. It requires NumPy, pandas and openpyxl.

```bash
python -m pip install openpyxl
python data_preparation/GEFCom2017FinalMatch_4level/prepare_causal261017.py /path/to/load.xlsx
python -m lagtcn.graphs Data/versions/causal261017/GEFCom2017FinalMatch_4level
```

The builder reads `meter_id`, `date` and `h1`–`h24` (`h1` is 00:00) and uses the hourly grid from January 2005 through December 2011. There are 61,344 timestamps and 158 nodes. It fills seven missing hours for the retained meters (987 cells) using the mean of earlier observed readings at the same calendar month, day and hour. If those readings are unavailable, it tries the observed value at lag 168 hours, then lag 24 hours. It then aggregates the repaired bottom-level series using the mapping. The test targets are observed. The input transform is `log1p` followed by global z-score normalization fitted on the first 80% of timestamps.
