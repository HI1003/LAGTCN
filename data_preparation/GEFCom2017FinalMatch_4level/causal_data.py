"""Causal missing-cell repair from observed data, with auditable donor indices."""
from __future__ import annotations
import numpy as np
import pandas as pd

VERSION = 'causal_calendar_lag168_24_v1'


def causal_fill(raw: pd.DataFrame):
    if not isinstance(raw.index, pd.DatetimeIndex) or not raw.index.is_unique:
        raise ValueError('Require a unique DatetimeIndex.')
    if not raw.index.equals(pd.date_range(raw.index[0], raw.index[-1], freq='h')):
        raise ValueError('Require an ordered complete hourly grid.')
    if not raw.columns.is_unique or raw.shape[1] == 0:
        raise ValueError('Require unique nonempty node columns.')
    values = raw.to_numpy(dtype=np.float64)
    observed = ~np.isnan(values)
    if not np.isfinite(values[observed]).all() or (values[observed] < 0).any():
        raise ValueError('Observed load must be finite and nonnegative; only NaN is missing.')
    repaired = values.copy()
    positions = np.arange(len(raw))
    lineage = []
    for pos in np.flatnonzero(~observed.all(axis=1)):
        ts = raw.index[pos]
        eligible = ((positions <= pos - 24) & (raw.index.year < ts.year)
                    & (raw.index.month == ts.month) & (raw.index.day == ts.day)
                    & (raw.index.hour == ts.hour))
        past_calendar = np.flatnonzero(eligible)
        for node in np.flatnonzero(~observed[pos]):
            donors = past_calendar[observed[past_calendar, node]]
            method = 'observed_previous_years_calendar_mean'
            if not len(donors):
                for lag in (168, 24):
                    if pos >= lag and observed[pos-lag, node]:
                        donors = np.array([pos-lag])
                        method = f'observed_lag_{lag}'
                        break
            if not len(donors):
                raise ValueError(f'No causal observed donor: timestamp={ts}, node={raw.columns[node]}')
            if not np.all(donors <= pos - 24):
                raise AssertionError('Donor not available for every 24h origin containing target.')
            repaired[pos, node] = values[donors, node].mean()
            lineage.append({'position':int(pos), 'timestamp':str(ts), 'node_index':int(node),
                            'node':str(raw.columns[node]), 'method':method,
                            'donor_positions':donors.tolist(),
                            'donor_timestamps':[str(raw.index[k]) for k in donors],
                            'value':float(repaired[pos,node])})
    if not np.array_equal(repaired[observed], values[observed]):
        raise AssertionError('An original observation was altered.')
    if not np.isfinite(repaired).all():
        raise AssertionError('Repair is incomplete.')
    return pd.DataFrame(repaired, index=raw.index, columns=raw.columns), observed, lineage
