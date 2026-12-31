from pathlib import Path

import numpy as np
import pytest
import torch
from fixed_runtime import FixedRuntime
from image_tools import ImageSize
from license_kit import License
from model_downloader import WeightsSettings

from ocr import TextRecognizerBackend, TextRecognizerSettings
from ocr.backends.recognition.ndl.character_set import CharacterSet
from ocr.backends.recognition.ndl.parameters import NdlRecognizerParameters
from ocr.backends.recognition.ndl.recognizer import NdlRecognizer
from ocr.backends.recognition.ndl.spacing_cleaner import SpacingCleaner


class TestSpacingCleaner:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("猫である。 名前は", "猫である。名前は"),
            ("二十一日 (水)", "二十一日(水)"),
            ("」 と言った", "」と言った"),
            ("東京 大阪", "東京 大阪"),
            ("Hello, world (2026)", "Hello, world (2026)"),
        ],
    )
    def test_clean(self, text: str, expected: str) -> None:
        assert SpacingCleaner.clean(text) == expected


class TestCharacterSet:
    def test_read(self, tmp_path: Path) -> None:
        path: Path = tmp_path / "NDLmoji.yaml"
        path.write_text('model:\n  charset_test: " あ\\"。"\n', encoding="utf-8")
        assert CharacterSet.read(path) == (" ", "あ", '"', "。")

    def test_other_file(self, tmp_path: Path) -> None:
        path: Path = tmp_path / "other.yaml"
        path.write_text("model: {}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no characters"):
            CharacterSet.read(path)


class TestNdlRecognizer:
    @staticmethod
    def _recognizer(classes: list[int]) -> NdlRecognizer:
        scores: torch.Tensor = torch.nn.functional.one_hot(torch.tensor(classes), 4).float()[None] * 50
        return NdlRecognizer(
            settings=TextRecognizerSettings(backend=TextRecognizerBackend.NDL, weights=WeightsSettings(name="x")),
            license=License.MIT,
            parameters=NdlRecognizerParameters(),
            model=FixedRuntime(lambda _: scores),
            input_size=ImageSize(width=32, height=8),
            characters=("あ", "い", "う"),
        )

    def test_text_ends_at_the_first_end(self) -> None:
        lines = self._recognizer([1, 1, 3, 0, 2]).recognize_rgb_arrays([np.zeros((5, 9, 3), dtype=np.uint8)])
        assert lines.texts == ("ああう",)
        assert lines.confidences == pytest.approx([1.0])

    def test_full_length_text_has_no_end(self) -> None:
        assert self._recognizer([1, 2]).recognize_rgb_arrays([np.zeros((5, 9, 3), dtype=np.uint8)]).texts == ("あい",)

    def test_nothing_read(self) -> None:
        lines = self._recognizer([0, 1]).recognize_rgb_arrays([np.zeros((5, 9, 3), dtype=np.uint8)])
        assert (lines.texts, lines.confidences.tolist()) == (("",), [0.0])
