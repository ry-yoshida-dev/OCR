import numpy as np
from array_type import BoolArray, Float32Array, Int64Array

from ..results import TextRegions


class ReadingOrder:
    """
    Orders the lines of an image as a person reads them.

    Mostly horizontal text is read in rows from the top, each from the left; mostly vertical text in columns from the
    right, each from the top. The image is taken as one block: columns of a newspaper page are not told apart.
    """

    @classmethod
    def order(cls, regions: TextRegions, is_vertical: BoolArray) -> Int64Array:
        """
        Order the lines.

        Parameters
        ----------
        regions : TextRegions
            Where the lines are.
        is_vertical : BoolArray
            Whether each line runs from top to bottom, shape (N,).

        Returns
        -------
        Int64Array
            Indices of the lines in reading order, shape (N,).
        """
        centers: Float32Array = regions.centers
        areas: Float32Array = regions.widths * regions.heights
        if float(areas[is_vertical].sum()) > float(areas[~is_vertical].sum()):
            return cls._grouped(-centers[:, 0], regions.widths, centers[:, 1])
        return cls._grouped(centers[:, 1], regions.heights, centers[:, 0])

    @staticmethod
    def _grouped(across: Float32Array, thicknesses: Float32Array, along: Float32Array) -> Int64Array:
        """Group lines whose centers differ by less than half a line across the text, and order each group along it."""
        ordered: list[int] = []
        group: list[int] = []
        for row in np.argsort(across, kind="stable").tolist():
            if group:
                reach: float = min(float(thicknesses[group[0]]), float(thicknesses[row])) / 2
                if float(across[row] - across[group[0]]) >= reach:
                    ordered.extend(sorted(group, key=lambda index: float(along[index])))
                    group = []
            group.append(row)
        ordered.extend(sorted(group, key=lambda index: float(along[index])))
        return np.array(ordered, dtype=np.int64)
