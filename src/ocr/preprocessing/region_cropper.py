import cv2
import numpy as np
from array_type import Float32Array, UInt8Array

from ..results import TextRegions


class RegionCropper:
    """
    Cuts regions of text out of an image, straightening slanted ones.
    """

    @staticmethod
    def crop(image: UInt8Array, regions: TextRegions) -> list[UInt8Array]:
        """
        Cut every region out.

        Parameters
        ----------
        image : UInt8Array
            Image of shape (H, W, 3) the regions refer to.
        regions : TextRegions
            Regions to cut out.

        Returns
        -------
        list[UInt8Array]
            One upright picture per region, at the scale of the image and at least one pixel wide and high.
        """
        pictures: list[UInt8Array] = []
        for corners, width, height in zip(regions, regions.widths.tolist(), regions.heights.tolist(), strict=True):
            columns: int = max(1, int(width))
            rows: int = max(1, int(height))
            target: Float32Array = np.array([[0, 0], [columns, 0], [columns, rows], [0, rows]], dtype=np.float32)
            transform: np.ndarray = cv2.getPerspectiveTransform(corners, target)
            picture: np.ndarray = cv2.warpPerspective(
                image, transform, (columns, rows), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            pictures.append(picture.astype(np.uint8))
        return pictures
