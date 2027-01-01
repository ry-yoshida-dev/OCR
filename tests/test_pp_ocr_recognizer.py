import numpy as np
import pytest
import torch
from fixed_runtime import FixedRuntime
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import WeightsSettings

from ocr import TextRecognizerBackend, TextRecognizerSettings
from ocr.backends.recognition.pp_ocr.parameters import PpOcrRecognizerParameters
from ocr.backends.recognition.pp_ocr.recognizer import PpOcrRecognizer
from ocr.backends.recognition.pp_ocr.text_decoder import TextDecoder


class TestTextDecoder:
    def test_repetitions_and_blanks(self) -> None:
        lines = TextDecoder(characters=("blank", "a", "b")).decode(
            np.array([[1, 1, 0, 1, 2], [0, 0, 0, 0, 0]]),
            np.array([[0.8, 0.1, 0.1, 0.6, 1.0], [1, 1, 1, 1, 1]], dtype=np.float32),
        )
        assert lines.texts == ("aab", "")
        assert lines.confidences == pytest.approx([0.8, 0.0])


class TestPpOcrRecognizer:
    @staticmethod
    def _recognizer(runtime: FixedRuntime, batch_size: int = 2) -> PpOcrRecognizer:
        return PpOcrRecognizer(
            settings=TextRecognizerSettings(
                backend=TextRecognizerBackend.PP_OCR,
                weights=WeightsSettings(name="x"),
                execution=RuntimeSettings(batch_size=batch_size),
            ),
            license=License.MIT,
            parameters=PpOcrRecognizerParameters(minimum_width=64, maximum_width=480),
            model=runtime,
            decoder=TextDecoder(characters=("blank", "a", "b", "c")),
        )

    def test_lines_keep_aspect_ratio_and_order(self) -> None:
        def brightest(values: torch.Tensor) -> torch.Tensor:
            """One character per line, chosen by its brightness."""
            classes: torch.Tensor = ((values[:, 0, 0, 0] + 1) * 1.5).round().long()
            return torch.nn.functional.one_hot(classes, 4).float()[:, None]

        runtime = FixedRuntime(brightest)
        widths: tuple[int, ...] = (200, 10, 2000)
        pictures = [np.full((24, w, 3), 85 * (i + 1), dtype=np.uint8) for i, w in enumerate(widths)]
        lines = self._recognizer(runtime).recognize_rgb_arrays(pictures)
        assert lines.texts == ("a", "b", "c")
        assert [tuple(values.shape) for values in runtime.inputs] == [(2, 3, 48, 400), (1, 3, 48, 480)]
        # The short line fills 20 columns; the rest is padding.
        assert runtime.inputs[0][0, 0, 0, 19] != 0 and not runtime.inputs[0][0, :, :, 20:].any()

    def test_picture_is_bgr_from_minus_one_to_one(self) -> None:
        runtime = FixedRuntime(lambda values: torch.zeros(len(values), 1, 4))
        self._recognizer(runtime).recognize_rgb_arrays([np.full((48, 64, 3), (255, 0, 51), dtype=np.uint8)])
        assert runtime.inputs[0][0, :, 0, 0].tolist() == pytest.approx([-0.6, -1.0, 1.0])

    def test_no_pictures(self) -> None:
        assert self._recognizer(FixedRuntime(lambda values: values)).recognize_rgb_arrays([]).texts == ()

    def test_characters_must_match_the_model(self) -> None:
        with pytest.raises(ValueError, match="classes"):
            self._recognizer(FixedRuntime(lambda values: torch.zeros(1, 5, 9))).recognize_rgb_arrays(
                [np.zeros((8, 8, 3), dtype=np.uint8)]
            )
