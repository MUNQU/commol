"""Figures: the style of a figure, the figure that compares results and the
forest plot of their intervals (guide: Running Simulations, Plotting)."""

from commol.plotting.compared import plot_compared
from commol.plotting.config import PlotConfig
from commol.plotting.forest import plot_forest

__all__ = [
    "PlotConfig",
    "plot_compared",
    "plot_forest",
]
