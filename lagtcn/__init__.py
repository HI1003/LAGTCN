"""LAGTCN forecasting and hierarchical reconciliation."""

__all__ = ["LAGTCN"]
__version__ = "0.2.0"


def __getattr__(name):
    # Keep python -m lagtcn.graphs from importing its own module twice.
    if name == "LAGTCN":
        from .model import LAGTCN
        return LAGTCN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
