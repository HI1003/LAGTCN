"""Settings shared by preparation and training for the three hourly series."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSettings:
    first_day: str
    hours: int
    levels: tuple[int, ...]
    csv_name: str
    hidden_dim: int
    learning_rate: float
    static_threshold: float
    adaptive_top_k: int
    dynamic_threshold: float
    version: str
    raw_name: str
    root: Path = Path("data_preparation")


LOAD_2012 = "GEFCom2012_2level"
QUALIFYING = "GEFCom2017QualifyingMatch_3level"
FINAL = "GEFCom2017FinalMatch_4level"

# S, A and D controls were selected separately on the validation split at seed 42.
SETTINGS = {
    LOAD_2012: DatasetSettings(
        "2004-01-01", 39600, (1, 20), "Load_GEFCom2012_hourly.csv",
        64, 0.0005, 0.5, 16, 0.6, "gefcom2012", "Load_GEFCom2012.csv",
    ),
    QUALIFYING: DatasetSettings(
        "2003-03-01", 130080, (1, 6, 8), "GEFCom2017QualifyingMatchDemand.csv",
        128, 0.001, 0.9, 4, 0.95, "gefcom2017q", "",
    ),
    FINAL: DatasetSettings(
        "2005-01-01", 61344, (1, 2, 14, 141), "load_final_filled.csv",
        128, 0.0005, 0.7, 96, 0.5, "causal261017", "load.xlsx",
    ),
}


def dataset_paths(directory: Path) -> tuple[Path, Path]:
    """Return the structure and prepared-file directories, including older flat builds."""
    if directory.name == "processed" and directory.parent.name in SETTINGS:
        return directory.parent, directory
    if directory.name in SETTINGS and (directory / "processed").is_dir():
        return directory, directory / "processed"
    return directory, directory
