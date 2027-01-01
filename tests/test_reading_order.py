import numpy as np
from region_factory import regions_of

from ocr.postprocessing import ReadingOrder


class TestReadingOrder:
    def test_rows_from_the_top_each_from_the_left(self) -> None:
        # The right half of the first row sits a little higher than the left one.
        regions = regions_of([(0, 100, 90, 120), (200, 0, 290, 20), (0, 4, 90, 24)])
        assert ReadingOrder.order(regions, np.zeros(3, dtype=np.bool_)).tolist() == [2, 1, 0]

    def test_columns_from_the_right_each_from_the_top(self) -> None:
        regions = regions_of([(0, 0, 20, 300), (100, 200, 120, 300), (102, 0, 122, 180)])
        assert ReadingOrder.order(regions, np.ones(3, dtype=np.bool_)).tolist() == [2, 1, 0]

    def test_larger_direction_decides(self) -> None:
        regions = regions_of([(0, 0, 40, 400), (100, 0, 140, 400), (0, 500, 50, 510)])
        order = ReadingOrder.order(regions, np.array([True, True, False]))
        assert order.tolist()[0] == 1

    def test_lines_less_than_half_a_line_apart_share_a_row(self) -> None:
        for offset, order in ((9, [1, 0]), (10, [0, 1])):
            regions = regions_of([(200, 0, 290, 20), (0, offset, 90, offset + 20)])
            assert ReadingOrder.order(regions, np.zeros(2, dtype=np.bool_)).tolist() == order

    def test_columns_less_than_half_a_line_apart_are_one(self) -> None:
        for offset, order in ((9, [1, 0]), (10, [0, 1])):
            regions = regions_of([(100, 200, 120, 300), (100 - offset, 0, 120 - offset, 180)])
            assert ReadingOrder.order(regions, np.ones(2, dtype=np.bool_)).tolist() == order

    def test_no_lines(self) -> None:
        assert ReadingOrder.order(regions_of([]), np.empty(0, dtype=np.bool_)).tolist() == []
