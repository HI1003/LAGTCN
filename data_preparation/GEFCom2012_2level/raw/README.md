# GEFCom2012 load data

[Download GEFCom2012.zip from the organizer](https://www.dropbox.com/s/epj9b57eivn79j7/GEFCom2012.zip?dl=1) · [Source and file descriptions](https://blog.drhongtao.com/2016/07/gefcom2012-load-forecasting-data.html)

Save the ZIP here as `GEFCom2012.zip`. The [builder](../../prepare.py) reads
`GEFCOM2012_Data/Load/Load_history.csv` and `Load_solution.csv` directly from it.
Only zones 1–20 enter the bottom level. Zone 21 is their sum.

The solution leaves 18 hours missing on June 30, 2008. For each zone and hour
from h7 to h24, the builder takes the mean for the same hour on June 30 of
2004–2007. This fills 360 values in the test period. The resulting test series includes these
reconstructed values. A completed `Load_GEFCom2012.csv` can also be used.

[Generate the processed files](../processed/README.md) · [Cite the data paper](https://doi.org/10.1016/j.ijforecast.2013.07.001)
