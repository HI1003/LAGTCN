# GEFCom2017 qualifying match

[Download Data.zip from the organizers](https://www.dropbox.com/s/no9r15m9nschl63/Data.zip?dl=1) · [Competition release](https://blog.drhongtao.com/2019/04/gefcom2017-hierarchical-probabilistic-load-forecasting.html) · [ISO New England zonal reports](https://www.iso-ne.com/isoexpress/web/reports/load-and-demand/-/tree/zone-info)

Save the ZIP here as `Data.zip`. The builder reads `GEFCom2017 Qualifying Match.zip`
inside it, including the 2003–2016 XLS and 2017 XLSX workbooks. The same download
also contains the final match.

The builder reads hourly demand for eight zones. From 2016, the three Massachusetts
sheets use the names `NEMA`, `SEMA` and `WCMA`. The `RT_Demand` values for 2016–2017
are rounded to two decimal places, with ties rounded up, to reproduce the
regional CSV exports. See [alternative inputs](../../README.md#regional-csvs).

[Generate the processed files](../processed/README.md) · [Cite the data paper](https://doi.org/10.1016/j.ijforecast.2019.02.006)
