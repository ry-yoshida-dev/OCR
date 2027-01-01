import cv2
import numpy as np
import pytest
import torch
from fixed_runtime import FixedRuntime
from image_tools import ImageSize
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import WeightsSettings
from PIL import Image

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

    def test_corners_follow_the_slant_of_the_text(self) -> None:
        # A bar of 120 by 20 pixels around (100, 60), turned by 15 degrees so that it descends to the right.
        along = np.array([np.cos(np.pi / 12), np.sin(np.pi / 12)])
        across = np.array([-along[1], along[0]])
        corners = np.array([100, 60]) + np.array([[-60, -10], [60, -10], [60, 10], [-60, 10]]) @ np.stack(
            [along, across]
        )
        scores = np.zeros((120, 200), dtype=np.uint8)
        cv2.fillPoly(scores, [np.round(corners).astype(np.int32)], (1,))
        regions = RegionExtractor(parameters=PpOcrDetectorParameters()).extract(
            scores.astype(np.float32), ImageSize(200, 120)
        )
        # Every side moves outwards by half of 120 * 20 * 1.5 / 140.
        half: float = 3600 / 140 / 2
        grown = np.array([100, 60]) + np.array(
            [[-60 - half, -10 - half], [60 + half, -10 - half], [60 + half, 10 + half], [-60 - half, 10 + half]]
        ) @ np.stack([along, across])
        assert len(regions) == 1
        np.testing.assert_allclose(regions.corners[0], grown, atol=2.0)

    def test_slanted_text_cut_by_the_border(self) -> None:
        # The rectangle around a bar that leaves the image at the right sticks out of it.
        scores = np.zeros((120, 200), dtype=np.uint8)
        cv2.fillPoly(scores, [np.array([[120, 40], [260, 80], [255, 98], [115, 58]], dtype=np.int32)], (1,))
        regions = RegionExtractor(parameters=PpOcrDetectorParameters()).extract(
            scores.astype(np.float32), ImageSize(200, 120)
        )
        assert len(regions) == 1
        assert regions.confidences[0] > 0.8
        assert regions.corners[..., 0].max() == 200.0

    def test_surest_region_comes_first(self) -> None:
        scores = np.zeros((100, 200), dtype=np.float32)
        scores[10:20, 10:60] = 0.7
        scores[40:50, 10:60] = 0.9
        scores[70:80, 10:60] = 0.8
        parameters = PpOcrDetectorParameters()
        regions = RegionExtractor(parameters=parameters).extract(scores, ImageSize(200, 100))
        assert regions.confidences == pytest.approx([0.9, 0.8, 0.7])
        assert regions.centers[:, 1] == pytest.approx([44.5, 74.5, 14.5], abs=0.01)
        one_only = RegionExtractor(parameters=PpOcrDetectorParameters(maximum_regions=1))
        assert len(one_only.extract(scores, ImageSize(200, 100))) == 1

    def test_shortest_side_that_is_kept(self) -> None:
        scores = np.zeros((100, 200), dtype=np.float32)
        # Rows 50 to 53 lie 3 pixels apart.
        scores[50:54, 10:60] = 0.9
        for minimum_side, count in ((3.0, 1), (3.5, 0)):
            extractor = RegionExtractor(parameters=PpOcrDetectorParameters(minimum_side=minimum_side))
            assert len(extractor.extract(scores, ImageSize(200, 100))) == count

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

    def test_one_image(self) -> None:
        detector = PpOcrDetector(
            settings=TextDetectorSettings(backend=TextDetectorBackend.PP_OCR, weights=WeightsSettings(name="x")),
            license=License.MIT,
            parameters=PpOcrDetectorParameters(limited_side=64),
            model=FixedRuntime(lambda values: (values.mean(1, keepdim=True) > 0).float()),
        )
        image: Image.Image = Image.new("RGB", (128, 64))
        image.paste((255, 255, 255), (20, 20, 100, 40))
        regions = detector.detect(image)
        assert regions.image_size == ImageSize(width=128, height=64)
        assert regions.centers[0] == pytest.approx([59.5, 29.5], abs=0.1)

    def test_no_images(self) -> None:
        detector = PpOcrDetector(
            settings=TextDetectorSettings(backend=TextDetectorBackend.PP_OCR, weights=WeightsSettings(name="x")),
            license=License.MIT,
            parameters=PpOcrDetectorParameters(),
            model=FixedRuntime(lambda values: values),
        )
        with pytest.raises(ValueError, match="at least one"):
            detector.detect_rgb_arrays([])
