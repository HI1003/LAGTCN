"""Read and repair the final-match subset. The CLI uses the shared preparation pipeline."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .causal_data import causal_fill
else:
    from causal_data import causal_fill


def load_final(workbook: Path | BytesIO, bottom: list[str], index: pd.DatetimeIndex,
               *, lineage: list | None = None) -> pd.DataFrame:
    """Take h1 as midnight and preserve the retained meters in mapping order."""
    from openpyxl import load_workbook

    book = load_workbook(workbook, read_only=True, data_only=True)
    raw = np.full((len(index), len(bottom)), np.nan)
    columns = {name: i for i, name in enumerate(bottom)}
    seen = set()
    try:
        rows = book.worksheets[0].iter_rows(values_only=True)
        headers = list(next(rows))
        meter, day = headers.index("meter_id"), headers.index("date")
        hours = [headers.index(f"h{hour}") for hour in range(1, 25)]
        for row in rows:
            # The organizer's workbook uses zero-padded text IDs, e.g. 0010.
            name = str(row[meter]).strip()
            if name.isdecimal():
                name = str(int(name))
            if name not in columns:
                continue
            stamp = pd.Timestamp(row[day])
            if pd.isna(stamp) or stamp != stamp.normalize():
                raise ValueError(f"invalid date for meter {name}")
            if stamp < index[0] or stamp > index[-1]:
                continue
            offset = (stamp - index[0]).days * 24
            if (offset, name) in seen:
                raise ValueError(f"duplicate meter/day: {name}, {stamp}")
            seen.add((offset, name))
            raw[offset:offset + 24, columns[name]] = [row[h] for h in hours]
    finally:
        book.close()
    missing = np.isnan(raw)
    if (missing.sum() != 987 or missing.all(axis=1).sum() != 7
            or missing[int(0.9 * len(index)):].any()):
        raise ValueError("expected seven missing hours across all retained meters before test")
    filled, observed, records = causal_fill(pd.DataFrame(raw, index=index, columns=bottom))
    if not np.array_equal(observed, ~missing) or len(records) != missing.sum():
        raise ValueError("repair history disagrees with original missing cells")
    if lineage is not None:
        lineage.extend({k: v for k, v in cell.items() if k != "value"} for cell in records)
    return filled


def prepare(workbook, destination):
    # Keep the original script entry point available from a source checkout.
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from data_preparation.prepare import prepare_dataset
    from lagtcn.settings import FINAL
    return prepare_dataset(FINAL, Path(workbook), output=destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(prepare(args.workbook, args.output))
