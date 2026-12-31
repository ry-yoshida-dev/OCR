from collections.abc import Sequence

import numpy as np
from array_type import UInt8Array
from image_container import HighBitDepth, ImageInput, PILImageContainer


class RgbImageConverter:
    """
    Brings images of any supported kind to RGB arrays.
    """

    @staticmethod
    def convert(images: Sequence[ImageInput]) -> list[UInt8Array]:
        """
        Convert images.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images.

        Returns
        -------
        list[UInt8Array]
            RGB arrays of shape (H, W, 3), in input order.

        Raises
        ------
        ValueError
            If an image has a high bit depth.
        """
        return [
            np.asarray(PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.RAISE).value, dtype=np.uint8)
            for image in images
        ]
