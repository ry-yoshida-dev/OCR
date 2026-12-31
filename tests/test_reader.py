from collections.abc import Sequence
from dataclasses import dataclass
from typing import override

import numpy as np
import pytest
from array_type import UInt8Array
from image_tools import ImageSize
from license_kit import License
from PIL import Image, ImageDraw, ImageFont
from region_factory import regions_of

from ocr import (
    READER_PRESETS,
    TEXT_DETECTION_WEIGHTS,
    TEXT_RECOGNITION_WEIGHTS,
    ReadingVisualizer,
    RecognizedTexts,
    TextDetector,
    TextReader,
    TextReaderLoader,
    TextReaderSettings,
    TextRecognizer,
    TextRegions,
)


@dataclass(frozen=True, eq=False, kw_only=True)
class BoxDetector(TextDetector):
    """Finds the same boxes in every image of a width."""

    boxes: dict[int, list[tuple[float, float, float, float]]]

    @override
    def _detect(self, images: Sequence[UInt8Array]) -> list[TextRegions]:
        return [
            TextRegions(
                corners=found.corners,
                confidences=found.confidences,
                image_size=ImageSize(width=image.shape[1], height=image.shape[0]),
            )
            for image in images
            for found in (regions_of(self.boxes[image.shape[1]]),)
        ]


@dataclass(frozen=True, eq=False, kw_only=True)
class SizeRecognizer(TextRecognizer):
    """Reads the size of a picture, and nothing in small ones."""

    prefix: str

    @override
    def _recognize(self, pictures: Sequence[UInt8Array]) -> RecognizedTexts:
        texts: list[str] = [f"{self.prefix}{p.shape[1]}x{p.shape[0]}" if p.shape[1] > 9 else "" for p in pictures]
        return RecognizedTexts(texts=tuple(texts), confidences=np.full(len(texts), 0.9, dtype=np.float32))


class TestTextReader:
    @staticmethod
    def _reader() -> TextReader:
        settings: TextReaderSettings = READER_PRESETS.load("reader/japanese_small")
        return TextReader(
            settings=settings,
            detector=BoxDetector(
                settings=settings.detector,
                license=License.MIT,
                boxes={100: [(0, 60, 50, 70), (0, 10, 50, 20), (90, 0, 95, 5)], 200: [], 300: [(10, 0, 30, 90)]},
            ),
            horizontal_recognizer=SizeRecognizer(
                settings=settings.horizontal_recognizer, license=License.MIT, prefix="h"
            ),
            vertical_recognizer=SizeRecognizer(settings=settings.vertical_recognizer, license=License.MIT, prefix="v"),
        )

    def test_every_image_gets_its_lines(self) -> None:
        images: list[Image.Image] = [Image.new("RGB", (width, 100)) for width in (100, 200, 300)]
        first, second, third = self._reader().read_images(images)
        assert [line.text for line in first] == ["h50x10", "h50x10"]
        assert [float(line.corners[0, 1]) for line in first] == [10.0, 60.0]
        assert len(second) == 0 and second.text == ""
        # The vertical line of 20 by 90 pixels was turned before it was read.
        assert third.text == "v90x20" and third[0].is_vertical

    def test_drawing_changes_the_lines_only(self) -> None:
        image: Image.Image = Image.new("RGB", (100, 100), "white")
        drawn: Image.Image = ReadingVisualizer().draw(image, self._reader().read(image))
        assert drawn.size == image.size and drawn.tobytes() != image.tobytes()
        with pytest.raises(ValueError, match="size"):
            ReadingVisualizer().draw(Image.new("RGB", (9, 9)), self._reader().read(image))


class TestPresets:
    @pytest.mark.parametrize("name", READER_PRESETS.names())
    def test_weights_are_in_the_catalogs(self, name: str) -> None:
        settings: TextReaderSettings = READER_PRESETS.load(name)
        assert settings.detector.weights.name in TEXT_DETECTION_WEIGHTS
        assert settings.horizontal_recognizer.weights.name in TEXT_RECOGNITION_WEIGHTS
        assert settings.vertical_recognizer.weights.name in TEXT_RECOGNITION_WEIGHTS

    @pytest.mark.pretrained
    @pytest.mark.parametrize("name", READER_PRESETS.names())
    def test_reads_a_line(self, name: str) -> None:
        image: Image.Image = Image.new("RGB", (640, 640), "white")
        draw: ImageDraw.ImageDraw = ImageDraw.Draw(image)
        draw.text((40, 40), "Hello World 2026", "black", ImageFont.load_default(40))
        assert TextReaderLoader.load(READER_PRESETS.load(name)).read(image).text == "Hello World 2026"
