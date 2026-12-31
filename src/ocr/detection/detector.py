from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from array_type import UInt8Array
from image_container import ImageInput
from license_kit import LicenseExpression

from ..preprocessing import RgbImageConverter
from ..results import TextRegions
from .settings import TextDetectorSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class TextDetector(ABC):
    """
    A loaded detector, which finds the lines of text in images without reading them.

    Attributes
    ----------
    settings : TextDetectorSettings
        Settings the detector was loaded with.
    license : LicenseExpression
        License of the weights.
    """

    settings: TextDetectorSettings
    license: LicenseExpression

    @abstractmethod
    def _detect(self, images: Sequence[UInt8Array]) -> list[TextRegions]:
        """
        Find the text of RGB images of shape (H, W, 3) and any sizes.

        Parameters
        ----------
        images : Sequence[UInt8Array]
            At least one image.

        Returns
        -------
        list[TextRegions]
            Regions of each image, in input order.
        """

    def detect(self, image: ImageInput) -> TextRegions:
        """
        Find the text of one image.

        Parameters
        ----------
        image : ImageInput
            Input image.

        Returns
        -------
        TextRegions
            Where the lines of text are.

        Raises
        ------
        ValueError
            If the image has a high bit depth.
        """
        return self.detect_images([image])[0]

    def detect_images(self, images: Sequence[ImageInput]) -> list[TextRegions]:
        """
        Find the text of many images, those of the same input size together.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images of any sizes.

        Returns
        -------
        list[TextRegions]
            Regions of each image, in input order.

        Raises
        ------
        ValueError
            If ``images`` is empty, or an image has a high bit depth.
        """
        return self.detect_rgb_arrays(RgbImageConverter.convert(images))

    def detect_rgb_arrays(self, images: Sequence[UInt8Array]) -> list[TextRegions]:
        """
        Find the text of many images already held as RGB arrays, without copying them.

        Parameters
        ----------
        images : Sequence[UInt8Array]
            RGB images of shape (H, W, 3) and any sizes.

        Returns
        -------
        list[TextRegions]
            Regions of each image, in input order.

        Raises
        ------
        ValueError
            If ``images`` is empty.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        return self._detect(images)
