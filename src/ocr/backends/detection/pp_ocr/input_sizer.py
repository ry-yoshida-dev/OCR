from dataclasses import dataclass
from typing import ClassVar

from image_tools import ImageSize

from .parameters import PpOcrDetectorParameters
from .side_limit import SideLimit


@dataclass(frozen=True, kw_only=True)
class InputSizer:
    """
    Decides the size an image is resized to for the model.

    Attributes
    ----------
    parameters : PpOcrDetectorParameters
        Parameters holding the limits.
    """

    parameters: PpOcrDetectorParameters
    STRIDE: ClassVar[int] = 32

    def input_size(self, image_size: ImageSize) -> ImageSize:
        """
        Size of the model input for an image.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image.

        Returns
        -------
        ImageSize
            About the same aspect ratio, with both sides multiples of the stride of the model.
        """
        shortest: int = min(image_size.width, image_size.height)
        longest: int = max(image_size.width, image_size.height)
        limited: int = self.parameters.limited_side
        scale: float
        match self.parameters.side_limit:
            case SideLimit.SHORTEST:
                scale = max(1.0, limited / shortest)
            case SideLimit.LONGEST:
                scale = min(1.0, limited / longest)
        scale = min(scale, self.parameters.maximum_side / longest)
        return ImageSize(width=self._rounded(image_size.width * scale), height=self._rounded(image_size.height * scale))

    @classmethod
    def _rounded(cls, side: float) -> int:
        return max(round(int(side) / cls.STRIDE) * cls.STRIDE, cls.STRIDE)
