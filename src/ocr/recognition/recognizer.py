from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import UInt8Array
from image_container import ImageInput
from license_kit import LicenseExpression

from ..preprocessing import RgbImageConverter
from ..results import RecognizedTexts
from .settings import TextRecognizerSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class TextRecognizer(ABC):
    """
    A loaded recognizer, which reads pictures of single lines of text.

    Attributes
    ----------
    settings : TextRecognizerSettings
        Settings the recognizer was loaded with.
    license : LicenseExpression
        License of the weights.
    """

    settings: TextRecognizerSettings
    license: LicenseExpression

    @abstractmethod
    def _recognize(self, pictures: Sequence[UInt8Array]) -> RecognizedTexts:
        """
        Read RGB pictures of shape (H, W, 3), whose lines run from left to right.

        Parameters
        ----------
        pictures : Sequence[UInt8Array]
            At least one picture.

        Returns
        -------
        RecognizedTexts
            Texts in input order.
        """

    def recognize(self, pictures: Sequence[ImageInput]) -> RecognizedTexts:
        """
        Read lines that run from left to right, or from top to bottom after a quarter turn counterclockwise.

        Parameters
        ----------
        pictures : Sequence[ImageInput]
            Pictures of one line each, of any sizes; none gives no texts.

        Returns
        -------
        RecognizedTexts
            Texts in input order.

        Raises
        ------
        ValueError
            If a picture has a high bit depth.
        """
        return self.recognize_rgb_arrays(RgbImageConverter.convert(pictures))

    def recognize_rgb_arrays(self, pictures: Sequence[UInt8Array]) -> RecognizedTexts:
        """
        Read lines already held as RGB arrays, without copying them.

        Parameters
        ----------
        pictures : Sequence[UInt8Array]
            RGB pictures of shape (H, W, 3), as ``recognize`` takes them.

        Returns
        -------
        RecognizedTexts
            Texts in input order.
        """
        if not pictures:
            return RecognizedTexts(texts=(), confidences=np.empty(0, dtype=np.float32))
        return self._recognize(pictures)
