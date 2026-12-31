from dataclasses import dataclass

from ..detection.settings import TextDetectorSettings
from ..recognition.settings import TextRecognizerSettings


@dataclass(frozen=True, kw_only=True)
class TextReaderSettings:
    """
    Everything needed to read the text of images: the ``reader`` section of a configuration.

    Attributes
    ----------
    detector : TextDetectorSettings
        Model that finds the lines.
    horizontal_recognizer : TextRecognizerSettings
        Model that reads lines running from left to right.
    vertical_recognizer : TextRecognizerSettings
        Model that reads lines running from top to bottom, turned a quarter counterclockwise. Settings equal to
        ``horizontal_recognizer`` load one model for both.
    minimum_vertical_aspect_ratio : float
        Height over width from which a line counts as vertical.
    minimum_confidence : float
        Lines read with less confidence are left out, in ``[0, 1]``; empty ones always are.

    Raises
    ------
    ValueError
        If ``minimum_vertical_aspect_ratio`` is not positive or ``minimum_confidence`` outside ``[0, 1]``.
    """

    detector: TextDetectorSettings
    horizontal_recognizer: TextRecognizerSettings
    vertical_recognizer: TextRecognizerSettings
    minimum_vertical_aspect_ratio: float = 1.5
    minimum_confidence: float = 0.5

    def __post_init__(self) -> None:
        if self.minimum_vertical_aspect_ratio <= 0.0:
            raise ValueError(
                f"minimum_vertical_aspect_ratio must be positive. got {self.minimum_vertical_aspect_ratio}"
            )
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError(f"minimum_confidence must be in [0, 1]. got {self.minimum_confidence}")
