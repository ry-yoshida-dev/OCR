from dataclasses import dataclass

from .side_limit import SideLimit


@dataclass(frozen=True, kw_only=True)
class PpOcrDetectorParameters:
    """
    The ``parameters`` section of ``TextDetectorSettings`` with ``backend: pp_ocr``. The defaults are the
    published ones.

    Attributes
    ----------
    side_limit : SideLimit
        Which side ``limited_side`` applies to.
    limited_side : int
        Side length in pixels images are resized to when ``side_limit`` says so.
    maximum_side : int
        Longest side of the model input, whatever ``side_limit``; a smaller one saves memory on elongated images.
    pixel_threshold : float
        Score above which a pixel counts as text, in ``[0, 1]``.
    region_threshold : float
        Lowest mean score of the pixels of a region, in ``[0, 1]``.
    expansion_ratio : float
        How far regions grow, since the model marks the core of a line only: by this times area over perimeter.
    minimum_side : float
        Shortest side of a marked core, in pixels of the model input.
    maximum_regions : int
        Most cores looked at per image.

    Raises
    ------
    ValueError
        If a threshold is outside ``[0, 1]`` or another value is not positive.
    """

    side_limit: SideLimit = SideLimit.SHORTEST
    limited_side: int = 736
    maximum_side: int = 4000
    pixel_threshold: float = 0.3
    region_threshold: float = 0.6
    expansion_ratio: float = 1.5
    minimum_side: float = 3.0
    maximum_regions: int = 1000

    def __post_init__(self) -> None:
        if not (0.0 <= self.pixel_threshold <= 1.0 and 0.0 <= self.region_threshold <= 1.0):
            raise ValueError(f"thresholds must be in [0, 1]. got {self.pixel_threshold} and {self.region_threshold}")
        sizes: tuple[float, ...] = (
            self.limited_side,
            self.maximum_side,
            self.expansion_ratio,
            self.minimum_side,
            self.maximum_regions,
        )
        if min(sizes) <= 0:
            raise ValueError(f"sides, expansion_ratio and maximum_regions must be positive. got {sizes}")
