"""LAGTCN forecasting and hierarchical reconciliation."""

__all__ = ["LAGTCN", "load_checkpoint"]
__version__ = "0.2.0"


def __getattr__(name):
    # Keep python -m lagtcn.graphs from importing its own module twice.
    if name in __all__:
        from . import model
        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
