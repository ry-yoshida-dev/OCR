from dataclasses import replace

import pytest
from model_downloader import WeightsSettings

import ocr
from ocr import (
    ReadingStyle,
    TextDetectorBackend,
    TextDetectorSettings,
    TextReaderSettings,
    TextRecognizerBackend,
    TextRecognizerSettings,
)
from ocr.backends.detection.pp_ocr.parameters import PpOcrDetectorParameters
from ocr.backends.recognition.pp_ocr.parameters import PpOcrRecognizerParameters


class TestPpOcrDetectorParameters:
    @pytest.mark.parametrize("threshold", [-0.1, 1.1])
    def test_thresholds_outside_their_range(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="thresholds"):
            PpOcrDetectorParameters(pixel_threshold=threshold)
        with pytest.raises(ValueError, match="thresholds"):
            PpOcrDetectorParameters(region_threshold=threshold)

    def test_limits_of_the_thresholds(self) -> None:
        PpOcrDetectorParameters(pixel_threshold=0.0, region_threshold=1.0)
        PpOcrDetectorParameters(pixel_threshold=1.0, region_threshold=0.0)

    def test_values_that_must_be_positive(self) -> None:
        defaults: PpOcrDetectorParameters = PpOcrDetectorParameters()
        with pytest.raises(ValueError, match="positive"):
            replace(defaults, limited_side=0)
        with pytest.raises(ValueError, match="positive"):
            replace(defaults, maximum_side=0)
        with pytest.raises(ValueError, match="positive"):
            replace(defaults, expansion_ratio=0.0)
        with pytest.raises(ValueError, match="positive"):
            replace(defaults, minimum_side=0)
        with pytest.raises(ValueError, match="positive"):
            replace(defaults, maximum_regions=0)


class TestPpOcrRecognizerParameters:
    def test_widths(self) -> None:
        assert PpOcrRecognizerParameters(minimum_width=16, maximum_width=16).maximum_width == 16
        for minimum_width, maximum_width in ((15, 320), (321, 320)):
            with pytest.raises(ValueError, match="minimum_width"):
                PpOcrRecognizerParameters(minimum_width=minimum_width, maximum_width=maximum_width)


class TestTextReaderSettings:
    @staticmethod
    def _settings(aspect_ratio: float = 1.5, confidence: float = 0.5) -> TextReaderSettings:
        recognizer = TextRecognizerSettings(backend=TextRecognizerBackend.PP_OCR, weights=WeightsSettings(name="x"))
        return TextReaderSettings(
            detector=TextDetectorSettings(backend=TextDetectorBackend.PP_OCR, weights=WeightsSettings(name="x")),
            horizontal_recognizer=recognizer,
            vertical_recognizer=recognizer,
            minimum_vertical_aspect_ratio=aspect_ratio,
            minimum_confidence=confidence,
        )

    def test_aspect_ratio_must_be_positive(self) -> None:
        assert self._settings(aspect_ratio=0.5).minimum_vertical_aspect_ratio == 0.5
        with pytest.raises(ValueError, match="aspect_ratio"):
            self._settings(aspect_ratio=0.0)

    def test_confidence_must_be_a_probability(self) -> None:
        assert [self._settings(confidence=value).minimum_confidence for value in (0.0, 1.0)] == [0.0, 1.0]
        for confidence in (-0.1, 1.1):
            with pytest.raises(ValueError, match="minimum_confidence"):
                self._settings(confidence=confidence)


class TestReadingStyle:
    def test_missing_font(self) -> None:
        with pytest.raises(FileNotFoundError, match=r"absent\.ttf"):
            ReadingStyle(font_path="absent.ttf")


class TestPackage:
    def test_every_public_name_exists(self) -> None:
        assert all(getattr(ocr, name) is not None for name in ocr.__all__)
        with pytest.raises(AttributeError, match="absent"):
            _ = getattr(ocr, "absent")  # noqa: B009
