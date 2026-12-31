from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array, Int64Array
from image_tools import ImageSize


@dataclass(frozen=True, eq=False, kw_only=True)
class TextRegions:
    """
    Where text was found in one image, a quadrilateral per line of text, not yet read.

    Attributes
    ----------
    corners : Float32Array
        Corners as (x, y) in pixels of the image, shape (N, 4, 2), clockwise from the top left one.
    confidences : Float32Array
        Confidence that each region holds text, in ``[0, 1]``, shape (N,).
    image_size : ImageSize
        Size of the image.

    Raises
    ------
    ValueError
        If a shape is wrong.
    """

    corners: Float32Array
    confidences: Float32Array
    image_size: ImageSize

    def __post_init__(self) -> None:
        if self.corners.ndim != 3 or self.corners.shape[1:] != (4, 2):
            raise ValueError(f"corners must have shape (N, 4, 2). got {self.corners.shape}")
        if self.confidences.shape != (len(self.corners),):
            raise ValueError(f"confidences must have shape ({len(self.corners)},). got {self.confidences.shape}")

    def __len__(self) -> int:
        return len(self.corners)

    def __iter__(self) -> Iterator[Float32Array]:
        return iter(self.corners)

    @property
    def widths(self) -> Float32Array:
        """
        Length of the longer of the upper and lower side of every region.

        Returns
        -------
        Float32Array
            Widths in pixels, shape (N,).
        """
        return self._side_lengths(0, 1, 3, 2)

    @property
    def heights(self) -> Float32Array:
        """
        Length of the longer of the left and right side of every region.

        Returns
        -------
        Float32Array
            Heights in pixels, shape (N,).
        """
        return self._side_lengths(0, 3, 1, 2)

    @property
    def centers(self) -> Float32Array:
        """
        Mean of the corners of every region.

        Returns
        -------
        Float32Array
            Centers as (x, y), shape (N, 2).
        """
        return self.corners.mean(axis=1, dtype=np.float32)

    def select(self, rows: Int64Array | BoolArray) -> "TextRegions":
        """
        Keep some regions, or reorder them.

        Parameters
        ----------
        rows : Int64Array | BoolArray
            Indices of the regions in their new order, or whether to keep each.

        Returns
        -------
        TextRegions
            The chosen regions.
        """
        return TextRegions(corners=self.corners[rows], confidences=self.confidences[rows], image_size=self.image_size)

    def _side_lengths(self, first: int, first_end: int, second: int, second_end: int) -> Float32Array:
        starts: Float32Array = self.corners[:, [first, second]]
        ends: Float32Array = self.corners[:, [first_end, second_end]]
        lengths: Float32Array = np.linalg.norm(ends - starts, axis=2).max(axis=1).astype(np.float32)
        return lengths
