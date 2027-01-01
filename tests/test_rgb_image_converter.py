import numpy as np
import pytest
from PIL import Image

from ocr.preprocessing import RgbImageConverter


class TestRgbImageConverter:
    def test_gray_images_get_three_channels(self) -> None:
        color, gray = RgbImageConverter.convert([Image.new("RGB", (4, 2), (1, 2, 3)), Image.new("L", (3, 5), 7)])
        assert color.shape == (2, 4, 3) and color[0, 0].tolist() == [1, 2, 3]
        assert gray.shape == (5, 3, 3) and np.unique(gray).tolist() == [7]

    def test_high_bit_depth(self) -> None:
        with pytest.raises(ValueError, match="high-bit-depth"):
            RgbImageConverter.convert([Image.fromarray(np.full((2, 2), 4000, dtype=np.uint16))])
