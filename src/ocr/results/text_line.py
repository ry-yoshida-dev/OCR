from dataclasses import dataclass

from array_type import Float32Array


@dataclass(frozen=True, eq=False, kw_only=True)
class TextLine:
    """
    One line of text read in an image.

    Attributes
    ----------
    text : str
        What the line says.
    confidence : float
        Mean confidence of its characters, in ``[0, 1]``.
    region_confidence : float
        Confidence that its region holds text, in ``[0, 1]``.
    corners : Float32Array
        Corners of the region as (x, y) in pixels of the image, shape (4, 2), clockwise from the top left one.
    is_vertical : bool
        Whether the line was read from top to bottom.
    """

    text: str
    confidence: float
    region_confidence: float
    corners: Float32Array
    is_vertical: bool
