"""The sum of several series that one panel of a figure draws."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SeriesSum(BaseModel):
    """
    One panel that draws the sum of several series under one label: an entry
    of the argument ``series`` of the figures of series.

    Each replicate or draw is summed first, and the band of a summed panel is
    the band of these sums, with the weights of the draws: not the sum of the
    bands of its parts.

    Attributes
    ----------
    label : str
        The title of the panel and the label of its `Axes`. The panel draws
        the observations of this label. It is not an output, a bin or an
        accumulator id of the model.
    series : list[str]
        The series summed: output names, or bin or accumulator ids, each of
        which stands for the sum of its outputs. No output is summed twice.

    Examples
    --------
    >>> total = SeriesSum(label="A and B", series=["A", "B"])
    >>> figure = results.plot.series(series=[total, "C"])
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str = Field(min_length=1, description="The label of the panel.")
    series: list[str] = Field(
        min_length=1, description="The output names, bin or accumulator ids summed."
    )

    @field_validator("series")
    @classmethod
    def _distinct(cls, series: list[str]) -> list[str]:
        """Refuse a series named twice."""
        repeated = sorted({name for name in series if series.count(name) > 1})
        if repeated:
            raise ValueError(f"A sum names {repeated} more than once.")
        return series
