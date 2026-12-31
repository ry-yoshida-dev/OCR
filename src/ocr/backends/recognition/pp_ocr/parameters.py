from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class PpOcrRecognizerParameters:
    """
    The ``parameters`` section of ``TextRecognizerSettings`` with ``backend: pp_ocr``. The defaults are the published
    ones.

    Attributes
    ----------
    minimum_width : int
        Width in pixels shorter lines are padded to, at a height of 48.
    maximum_width : int
        Width longer lines are squeezed to.

    Raises
    ------
    ValueError
        If ``minimum_width`` is below 16 or above ``maximum_width``.
    """

    minimum_width: int = 320
    maximum_width: int = 3200

    def __post_init__(self) -> None:
        if not 16 <= self.minimum_width <= self.maximum_width:
            raise ValueError(
                f"16 <= minimum_width <= maximum_width must hold. got {self.minimum_width} and {self.maximum_width}"
            )
