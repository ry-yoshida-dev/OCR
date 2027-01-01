import numpy as np
import pytest
from image_tools import ImageSize
from region_factory import regions_of

from ocr import ReadingResult, RecognizedTexts, TextRegions


class TestTextRegions:
    def test_sides_of_a_slanted_region(self) -> None:
        regions: TextRegions = TextRegions(
            corners=np.array([[[0, 0], [30, 40], [22, 46], [-8, 6]]], dtype=np.float32),
            confidences=np.ones(1, dtype=np.float32),
            image_size=ImageSize(width=100, height=100),
        )
        assert regions.widths == pytest.approx([50.0])
        assert regions.heights == pytest.approx([10.0])

    def test_no_regions(self) -> None:
        regions: TextRegions = regions_of([])
        assert len(regions) == 0
        assert regions.widths.shape == (0,)
        assert regions.centers.shape == (0, 2)

    @pytest.mark.parametrize("shape", [(1, 4), (1, 4, 3), (1, 3, 2)])
    def test_wrong_shape(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="corners"):
            TextRegions(
                corners=np.zeros(shape, dtype=np.float32),
                confidences=np.ones(1, dtype=np.float32),
                image_size=ImageSize(width=1, height=1),
            )

    def test_every_region_has_a_confidence(self) -> None:
        with pytest.raises(ValueError, match="confidences"):
            TextRegions(
                corners=np.zeros((2, 4, 2), dtype=np.float32),
                confidences=np.ones(1, dtype=np.float32),
                image_size=ImageSize(width=1, height=1),
            )


class TestRecognizedTexts:
    def test_every_text_has_a_confidence(self) -> None:
        with pytest.raises(ValueError, match="confidences"):
            RecognizedTexts(texts=("a", "b"), confidences=np.ones(1, dtype=np.float32))


class TestReadingResult:
    def test_lines_follow_a_selection(self) -> None:
        result: ReadingResult = ReadingResult(
            regions=regions_of([(0, 0, 10, 5), (0, 10, 5, 30)]),
            recognized=RecognizedTexts(texts=("a", "b"), confidences=np.array([0.5, 0.75], dtype=np.float32)),
            is_vertical=np.array([False, True]),
        ).select(np.array([1, 0]))
        assert result.text == "b\na"
        assert result[0].is_vertical and result[0].confidence == 0.75
        assert result[0].corners[0].tolist() == [0.0, 10.0]
        assert [line.text for line in result] == ["b", "a"]

    def test_lengths_must_agree(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            ReadingResult(
                regions=regions_of([(0, 0, 1, 1)]),
                recognized=RecognizedTexts(texts=(), confidences=np.empty(0, dtype=np.float32)),
                is_vertical=np.array([False]),
            )
