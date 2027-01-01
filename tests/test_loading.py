from pathlib import Path

import numpy as np
import pytest
import torch
from checkpoints import save_detector, save_ndl_recognizer, save_recognizer
from hugging_face_account import HubSettings
from image_tools import ImageSize
from inference_engine import Device, RuntimeKind, RuntimeSettings
from license_kit import IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader, WeightsSettings
from PIL import Image

from ocr import (
    TextDetectorBackend,
    TextDetectorLoader,
    TextDetectorSettings,
    TextReaderLoader,
    TextReaderSettings,
    TextRecognizerBackend,
    TextRecognizerLoader,
    TextRecognizerSettings,
)
from ocr.backends.detection.pp_ocr.detector import PpOcrDetector
from ocr.backends.recognition.ndl.recognizer import NdlRecognizer
from ocr.backends.recognition.pp_ocr.architecture import PpOcrRecognizerArchitecture
from ocr.backends.recognition.pp_ocr.recognizer import PpOcrRecognizer

OFFLINE: ModelDownloader = ModelDownloader(hub_settings=HubSettings(is_offline=True))
CPU: RuntimeSettings = RuntimeSettings(device=Device.CPU)
CPU_ONNX: RuntimeSettings = RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX, batch_size=4)


def detector_settings(directory: Path) -> TextDetectorSettings:
    return TextDetectorSettings(
        backend=TextDetectorBackend.PP_OCR,
        parameters={"limited_side": 64, "side_limit": "longest"},
        weights=WeightsSettings(name=str(directory), license=License.MIT),
        execution=CPU,
    )


def pp_ocr_settings(directory: Path) -> TextRecognizerSettings:
    return TextRecognizerSettings(
        backend=TextRecognizerBackend.PP_OCR,
        parameters={"minimum_width": 32},
        weights=WeightsSettings(name=str(directory), license=License.MIT),
        execution=CPU,
    )


def ndl_settings(path: Path, execution: RuntimeSettings = CPU_ONNX) -> TextRecognizerSettings:
    return TextRecognizerSettings(
        backend=TextRecognizerBackend.NDL,
        weights=WeightsSettings(name=str(path), license=License.CC_BY_4_0),
        execution=execution,
    )


class TestPpOcrDetectorLoading:
    def test_scores_are_those_of_the_checkpoint(self, tmp_path: Path) -> None:
        source: torch.nn.Module = save_detector(tmp_path)
        detector = TextDetectorLoader.load(detector_settings(tmp_path), OFFLINE)
        assert isinstance(detector, PpOcrDetector)
        assert detector.license == License.MIT
        assert detector.parameters.limited_side == 64
        images: torch.Tensor = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            expected: torch.Tensor = source(pixel_values=images)["last_hidden_state"]
        (scores,) = detector.model.run_tensors({"pixel_values": images}).values()
        assert scores.shape == (1, 1, 64, 96)
        torch.testing.assert_close(scores, expected)

    def test_other_runtime(self, tmp_path: Path) -> None:
        settings = TextDetectorSettings(
            backend=TextDetectorBackend.PP_OCR, weights=WeightsSettings(name=str(tmp_path)), execution=CPU_ONNX
        )
        with pytest.raises(ValueError, match="PyTorch only"):
            TextDetectorLoader.load(settings, OFFLINE)

    def test_checkpoint_of_a_recognizer(self, tmp_path: Path) -> None:
        save_recognizer(tmp_path, ["blank", "a"])
        with pytest.raises(ValueError, match="pp_ocrv6_tiny_rec"):
            TextDetectorLoader.load(detector_settings(tmp_path), OFFLINE)

    def test_forbidden_use(self, tmp_path: Path) -> None:
        commercial = IntendedUse(
            is_commercial=True,
            is_research_only=False,
            is_used_for_ai_training=False,
            is_modified=False,
            is_combined=False,
            is_redistributed=False,
            is_offered_over_network=False,
        )
        downloader = ModelDownloader(
            hub_settings=HubSettings(is_offline=True), use_policy=UsePolicy(intended_use=commercial)
        )
        settings = TextDetectorSettings(
            backend=TextDetectorBackend.PP_OCR,
            weights=WeightsSettings(name=str(tmp_path), license=License.CC_BY_NC_4_0),
            execution=CPU,
        )
        with pytest.raises(UseRestrictionError):
            TextDetectorLoader.load(settings, downloader)


class TestPpOcrRecognizerLoading:
    @pytest.mark.parametrize("architecture", list(PpOcrRecognizerArchitecture))
    def test_scores_and_characters_are_those_of_the_checkpoint(
        self, tmp_path: Path, architecture: PpOcrRecognizerArchitecture
    ) -> None:
        source: torch.nn.Module = save_recognizer(tmp_path, ["blank", "a", "b"], architecture)
        recognizer = TextRecognizerLoader.load(pp_ocr_settings(tmp_path), OFFLINE)
        assert isinstance(recognizer, PpOcrRecognizer)
        assert recognizer.license == License.MIT
        assert recognizer.parameters.minimum_width == 32
        assert recognizer.decoder.characters == ("blank", "a", "b")
        images: torch.Tensor = torch.rand(2, 3, 48, 64)
        with torch.no_grad():
            expected: torch.Tensor = source(pixel_values=images)["last_hidden_state"]
        (scores,) = recognizer.model.run_tensors({"pixel_values": images}).values()
        torch.testing.assert_close(scores, expected)
        assert len(recognizer.recognize([Image.new("RGB", (30, 9))])) == 1

    def test_checkpoint_without_characters(self, tmp_path: Path) -> None:
        save_recognizer(tmp_path, [])
        with pytest.raises(ValueError, match="names no characters"):
            TextRecognizerLoader.load(pp_ocr_settings(tmp_path), OFFLINE)

    def test_other_runtime(self, tmp_path: Path) -> None:
        settings = TextRecognizerSettings(
            backend=TextRecognizerBackend.PP_OCR, weights=WeightsSettings(name=str(tmp_path)), execution=CPU_ONNX
        )
        with pytest.raises(ValueError, match="PyTorch only"):
            TextRecognizerLoader.load(settings, OFFLINE)


class TestNdlRecognizerLoading:
    SCORES: np.ndarray = np.eye(4, dtype=np.float32)[None, [3, 1, 0]] * 50

    def test_reads_with_the_characters_next_to_the_model(self, tmp_path: Path) -> None:
        save_ndl_recognizer(tmp_path / "model.onnx", self.SCORES, "あいう")
        recognizer = TextRecognizerLoader.load(ndl_settings(tmp_path / "model.onnx"), OFFLINE)
        assert isinstance(recognizer, NdlRecognizer)
        assert recognizer.license == License.CC_BY_4_0
        assert recognizer.input_size == ImageSize(width=256, height=24)
        # The files take one line at a time, whatever the settings ask for.
        assert recognizer.settings.execution.batch_size == 1
        assert recognizer.recognize([Image.new("RGB", (30, 9))] * 2).texts == ("うあ", "うあ")

    def test_model_without_a_fixed_size(self, tmp_path: Path) -> None:
        save_ndl_recognizer(tmp_path / "model.onnx", self.SCORES, "あいう", input_shape=(1, 3, 24, "width"))
        with pytest.raises(ValueError, match="fixed size"):
            TextRecognizerLoader.load(ndl_settings(tmp_path / "model.onnx"), OFFLINE)

    def test_model_without_its_characters(self, tmp_path: Path) -> None:
        save_ndl_recognizer(tmp_path / "model.onnx", self.SCORES, "あいう")
        (tmp_path / "NDLmoji.yaml").unlink()
        with pytest.raises(FileNotFoundError, match="NDLmoji"):
            TextRecognizerLoader.load(ndl_settings(tmp_path / "model.onnx"), OFFLINE)

    def test_other_runtime(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="ONNX Runtime only"):
            TextRecognizerLoader.load(ndl_settings(tmp_path / "model.onnx", CPU), OFFLINE)


class TestReaderLoading:
    def test_equal_recognizer_settings_load_one_model(self, tmp_path: Path) -> None:
        for name in ("detector", "recognizer"):
            (tmp_path / name).mkdir()
        save_detector(tmp_path / "detector")
        save_recognizer(tmp_path / "recognizer", ["blank", "a"])
        save_ndl_recognizer(tmp_path / "model.onnx", TestNdlRecognizerLoading.SCORES, "あいう")
        horizontal: TextRecognizerSettings = pp_ocr_settings(tmp_path / "recognizer")
        shared = TextReaderLoader.load(
            TextReaderSettings(
                detector=detector_settings(tmp_path / "detector"),
                horizontal_recognizer=horizontal,
                vertical_recognizer=pp_ocr_settings(tmp_path / "recognizer"),
            ),
            OFFLINE,
        )
        assert shared.vertical_recognizer is shared.horizontal_recognizer
        separate = TextReaderLoader.load(
            TextReaderSettings(
                detector=detector_settings(tmp_path / "detector"),
                horizontal_recognizer=horizontal,
                vertical_recognizer=ndl_settings(tmp_path / "model.onnx"),
            ),
            OFFLINE,
        )
        assert isinstance(separate.horizontal_recognizer, PpOcrRecognizer)
        assert isinstance(separate.vertical_recognizer, NdlRecognizer)
