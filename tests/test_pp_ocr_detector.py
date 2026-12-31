import numpy as np
import pytest
import torch
from fixed_runtime import FixedRuntime
from image_tools import ImageSize
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import WeightsSettings

from ocr import TextDetectorBackend, TextDetectorSettings
from ocr.backends.detection.pp_ocr.detector import PpOcrDetector
from ocr.backends.detection.pp_ocr.input_sizer import InputSizer
from ocr.backends.detection.pp_ocr.parameters import PpOcrDetectorParameters
from ocr.backends.detection.pp_ocr.region_extractor import RegionExtractor
from ocr.backends.detection.pp_ocr.side_limit import SideLimit


class TestInputSizer:
    @pytest.mark.parametrize(
        ("size", "expected"),
        [((900, 260), (2560, 736)), ((1280, 1707), (1280, 1696)), ((10, 1), (4000, 384)), ((9000, 3000), (4000, 1344))],
    )
    def test_shortest_side(self, size: tuple[int, int], expected: tuple[int, int]) -> None:
        found: ImageSize = InputSizer(parameters=PpOcrDetectorParameters()).input_size(ImageSize(*size))
        assert (found.width, found.height) == expected

    def test_longest_side_only_shrinks(self) -> None:
        sizer = InputSizer(parameters=PpOcrDetectorParameters(side_limit=SideLimit.LONGEST, limited_side=960))
        assert sizer.input_size(ImageSize(1920, 960)) == ImageSize(960, 480)
        assert sizer.input_size(ImageSize(320, 64)) == ImageSize(320, 64)


class TestRegionExtractor:
    def test_core_grows_and_scales_to_the_image(self) -> None:
        scores = np.zeros((100, 200), dtype=np.float32)
        scores[40:51, 20:121] = 0.9
        regions = RegionExtractor(parameters=PpOcrDetectorParameters()).extract(scores, ImageSize(400, 200))
        assert regions.confidences == pytest.approx([0.9])
        # 100 by 10 grows by 100 * 10 * 1.5 / 110 in all, half on each side, then doubles.
        growth: float = 1500 / 110 / 2
        left, top = regions.corners[0, 0]
        right, bottom = regions.corners[0, 2]
        assert (left, right) == pytest.approx((2 * (20 - growth), 2 * (120 + growth)), abs=0.01)
        assert (top, bottom) == pytest.approx((2 * (40 - growth), 2 * (50 + growth)), abs=0.01)

    def test_weak_and_small_cores_are_left_out(self) -> None:
        scores = np.zeros((100, 200), dtype=np.float32)
        scores[10:20, 10:60] = 0.5
        scores[50:52, 10:60] = 0.9
        assert len(RegionExtractor(parameters=PpOcrDetectorParameters()).extract(scores, ImageSize(200, 100))) == 0

    def test_regions_stay_inside_the_image(self) -> None:
        scores = np.zeros((64, 64), dtype=np.float32)
        scores[0:20, 0:64] = 1.0
        corners = RegionExtractor(parameters=PpOcrDetectorParameters()).extract(scores, ImageSize(64, 64)).corners
        assert corners.min() >= 0.0 and corners.max() <= 64.0


class TestPpOcrDetector:
    def test_images_of_different_sizes_keep_their_order(self) -> None:
        runtime = FixedRuntime(lambda values: (values.mean(1, keepdim=True) > 0).float())
        detector = PpOcrDetector(
            settings=TextDetectorSettings(
                backend=TextDetectorBackend.PP_OCR,
                weights=WeightsSettings(name="x"),
                execution=RuntimeSettings(batch_size=2),
            ),
            license=License.MIT,
            parameters=PpOcrDetectorParameters(limited_side=64),
            model=runtime,
        )
        images = [np.zeros((h, w, 3), dtype=np.uint8) for h, w in ((64, 96), (96, 64), (64, 96), (64, 96))]
        for index, image in enumerate(images):
            image[20:40, 10 : 30 + index * 8] = 255
        found = detector.detect_rgb_arrays(images)
        assert [len(regions) for regions in found] == [1, 1, 1, 1]
        assert np.argsort([regions.widths[0] for regions in found]).tolist() == [0, 1, 2, 3]
        assert sorted(len(values) for values in runtime.inputs) == [1, 1, 2]

    def test_channels_are_bgr_with_the_statistics_in_that_order(self) -> None:
        runtime = FixedRuntime(lambda values: torch.zeros(len(values), 1, *values.shape[2:]))
        detector = PpOcrDetector(
            settings=TextDetectorSettings(backend=TextDetectorBackend.PP_OCR, weights=WeightsSettings(name="x")),
            license=License.MIT,
            parameters=PpOcrDetectorParameters(limited_side=32),
            model=runtime,
        )
        detector.detect_rgb_arrays([np.full((32, 32, 3), (255, 0, 0), dtype=np.uint8)])
        assert runtime.inputs[0][0, :, 0, 0].tolist() == pytest.approx(
            [-0.485 / 0.229, -0.456 / 0.224, (1 - 0.406) / 0.225], abs=1e-5
        )

    def test_no_images(self) -> None:
        detector = PpOcrDetector(
            settings=TextDetectorSettings(backend=TextDetectorBackend.PP_OCR, weights=WeightsSettings(name="x")),
            license=License.MIT,
            parameters=PpOcrDetectorParameters(),
            model=FixedRuntime(lambda values: values),
        )
        with pytest.raises(ValueError, match="at least one"):
            detector.detect_rgb_arrays([])
