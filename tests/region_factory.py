import numpy as np
from image_tools import ImageSize

from ocr import TextRegions


def regions_of(boxes: list[tuple[float, float, float, float]]) -> TextRegions:
    """Upright regions of (left, top, right, bottom) boxes in an image of 1000 by 1000 pixels."""
    corners: list[list[tuple[float, float]]] = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, y0, x1, y1 in boxes]
    return TextRegions(
        corners=np.array(corners, dtype=np.float32).reshape(-1, 4, 2),
        confidences=np.ones(len(boxes), dtype=np.float32),
        image_size=ImageSize(width=1000, height=1000),
    )
