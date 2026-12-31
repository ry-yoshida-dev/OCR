from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array, Int64Array, UInt8Array
from image_container import ImageInput

from ..detection.detector import TextDetector
from ..postprocessing import ReadingOrder
from ..preprocessing import RegionCropper, RgbImageConverter
from ..recognition.recognizer import TextRecognizer
from ..results import ReadingResult, RecognizedTexts, TextRegions
from .settings import TextReaderSettings


@dataclass(frozen=True, eq=False, kw_only=True)
class TextReader:
    """
    Reads the text of images: finds the lines, reads each with the recognizer of its direction, and orders them.

    Attributes
    ----------
    settings : TextReaderSettings
        Settings the reader was loaded with.
    detector : TextDetector
        Finds the lines.
    horizontal_recognizer : TextRecognizer
        Reads lines running from left to right.
    vertical_recognizer : TextRecognizer
        Reads lines running from top to bottom.
    """

    settings: TextReaderSettings
    detector: TextDetector
    horizontal_recognizer: TextRecognizer
    vertical_recognizer: TextRecognizer

    def read(self, image: ImageInput) -> ReadingResult:
        """
        Read the text of one image.

        Parameters
        ----------
        image : ImageInput
            Input image.

        Returns
        -------
        ReadingResult
            Lines in reading order.

        Raises
        ------
        ValueError
            If the image has a high bit depth.
        """
        return self.read_images([image])[0]

    def read_images(self, images: Sequence[ImageInput]) -> list[ReadingResult]:
        """
        Read the text of many images, batching the lines of all of them together.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images of any sizes.

        Returns
        -------
        list[ReadingResult]
            Lines of each image in reading order, in input order.

        Raises
        ------
        ValueError
            If ``images`` is empty, or an image has a high bit depth.
        """
        rgb_images: list[UInt8Array] = RgbImageConverter.convert(images)
        regions: list[TextRegions] = self.detector.detect_rgb_arrays(rgb_images)
        is_vertical: list[BoolArray] = [
            found.heights >= self.settings.minimum_vertical_aspect_ratio * found.widths for found in regions
        ]
        pictures: list[UInt8Array] = [
            picture
            for image, found in zip(rgb_images, regions, strict=True)
            for picture in RegionCropper.crop(image, found)
        ]
        recognized: RecognizedTexts = self._recognize(pictures, np.concatenate(is_vertical))
        results: list[ReadingResult] = []
        first: int = 0
        for found, is_found_vertical in zip(regions, is_vertical, strict=True):
            rows: slice = slice(first, first + len(found))
            first += len(found)
            results.append(
                self._ordered(
                    ReadingResult(
                        regions=found,
                        recognized=RecognizedTexts(
                            texts=recognized.texts[rows], confidences=recognized.confidences[rows]
                        ),
                        is_vertical=is_found_vertical,
                    )
                )
            )
        return results

    def _recognize(self, pictures: Sequence[UInt8Array], is_vertical: BoolArray) -> RecognizedTexts:
        texts: list[str] = [""] * len(pictures)
        confidences: Float32Array = np.zeros(len(pictures), dtype=np.float32)
        for recognizer, is_chosen in (
            (self.horizontal_recognizer, ~is_vertical),
            (self.vertical_recognizer, is_vertical),
        ):
            rows: list[int] = np.flatnonzero(is_chosen).tolist()
            lines: RecognizedTexts = recognizer.recognize_rgb_arrays(
                [np.rot90(pictures[row]) if is_vertical[row] else pictures[row] for row in rows]
            )
            for row, text in zip(rows, lines.texts, strict=True):
                texts[row] = text
            confidences[rows] = lines.confidences
        return RecognizedTexts(texts=tuple(texts), confidences=confidences)

    def _ordered(self, result: ReadingResult) -> ReadingResult:
        kept: list[int] = [
            row
            for row, line in enumerate(result)
            if line.text.strip() and line.confidence >= self.settings.minimum_confidence
        ]
        chosen: ReadingResult = result.select(np.array(kept, dtype=np.int64))
        order: Int64Array = ReadingOrder.order(chosen.regions, chosen.is_vertical)
        return chosen.select(order)
