import numpy as np
from image_tools import ImageSize
from region_factory import regions_of

from ocr import TextRegions
from ocr.preprocessing import RegionCropper


class TestRegionCropper:
    def test_upright_region_is_copied(self) -> None:
        image = np.random.default_rng(0).integers(0, 256, (50, 60, 3), dtype=np.uint8)
        (picture,) = RegionCropper.crop(image, regions_of([(10, 5, 40, 25)]))
        np.testing.assert_array_equal(picture, image[5:25, 10:40])

    def test_turned_region_is_straightened(self) -> None:
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        image[10:30, 15:20] = 200
        # The text starts at the bottom: its top left corner is the lower left one.
        regions: TextRegions = TextRegions(
            corners=np.array([[[15, 30], [15, 10], [20, 10], [20, 30]]], dtype=np.float32),
            confidences=np.ones(1, dtype=np.float32),
            image_size=ImageSize(width=40, height=40),
        )
        (picture,) = RegionCropper.crop(image, regions)
        assert picture.shape == (5, 20, 3)
        assert picture[2, 2:-2].min() == 200

    def test_degenerate_region_gives_a_pixel(self) -> None:
        (picture,) = RegionCropper.crop(np.zeros((9, 9, 3), dtype=np.uint8), regions_of([(3, 3, 3.2, 3.2)]))
        assert picture.shape == (1, 1, 3)
