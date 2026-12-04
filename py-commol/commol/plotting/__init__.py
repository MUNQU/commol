"""Figures: the style of a figure, the figure that compares results, the panel
of a sum of series and the forest plot of their intervals (guide: Running
Simulations, Plotting)."""

from commol.plotting.compared import plot_compared
from commol.plotting.config import PlotConfig
from commol.plotting.forest import plot_forest
from commol.plotting.sums import SeriesSum

__all__ = [
    "PlotConfig",
    "SeriesSum",
    "plot_compared",
    "plot_forest",
]
