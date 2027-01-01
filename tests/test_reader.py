from collections.abc import Sequence
from dataclasses import dataclass, field, replace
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


@dataclass(frozen=True, eq=False, kw_only=True)
class RecordingRecognizer(TextRecognizer):
    """Keeps the pictures it was given."""

    pictures: list[UInt8Array] = field(default_factory=list[UInt8Array])

    @override
    def _recognize(self, pictures: Sequence[UInt8Array]) -> RecognizedTexts:
        self.pictures.extend(pictures)
        return RecognizedTexts(texts=("a",) * len(pictures), confidences=np.ones(len(pictures), dtype=np.float32))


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

    def test_vertical_lines_are_turned_counterclockwise(self) -> None:
        reader: TextReader = self._reader()
        recorder = RecordingRecognizer(settings=reader.settings.vertical_recognizer, license=License.MIT)
        image: Image.Image = Image.new("RGB", (300, 100))
        image.paste((255, 255, 255), (10, 0, 30, 20))
        replace(reader, vertical_recognizer=recorder).read(image)
        (picture,) = recorder.pictures
        # The top of the line comes to the left.
        assert picture.shape == (20, 90, 3)
        assert picture[:, :18].min() == 255 and picture[:, 22:].max() == 0

    @pytest.mark.parametrize(("aspect_ratio", "is_vertical"), [(4.5, True), (4.6, False)])
    def test_vertical_from_the_aspect_ratio_on(self, aspect_ratio: float, is_vertical: bool) -> None:
        reader: TextReader = self._reader()
        settings: TextReaderSettings = replace(reader.settings, minimum_vertical_aspect_ratio=aspect_ratio)
        (line,) = replace(reader, settings=settings).read(Image.new("RGB", (300, 100)))
        assert line.is_vertical is is_vertical

    @pytest.mark.parametrize(("minimum_confidence", "count"), [(0.89, 1), (0.91, 0)])
    def test_unsure_lines_are_left_out(self, minimum_confidence: float, count: int) -> None:
        reader: TextReader = self._reader()
        settings: TextReaderSettings = replace(reader.settings, minimum_confidence=minimum_confidence)
        assert len(replace(reader, settings=settings).read(Image.new("RGB", (300, 100)))) == count

    def test_outline_runs_along_the_region(self) -> None:
        image: Image.Image = Image.new("RGB", (300, 100), "white")
        drawn: Image.Image = ReadingVisualizer().draw(image, self._reader().read(image))
        # The style draws outlines in #0a7cff and leaves the inside as it is.
        assert drawn.getpixel((30, 80)) == (0x0A, 0x7C, 0xFF)
        assert drawn.getpixel((20, 80)) == (255, 255, 255)
        assert drawn.getpixel((200, 80)) == (255, 255, 255)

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
