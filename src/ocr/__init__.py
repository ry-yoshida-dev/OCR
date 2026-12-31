"""
Reading the text of images: finding its lines, recognizing them, and putting them in order.

Results and backend names import without ``torch``; everything else is imported on first access.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .detection import TextDetectorBackend
from .recognition import TextRecognizerBackend
from .results import ReadingResult, RecognizedTexts, TextLine, TextRegions

if TYPE_CHECKING:
    from .detection.detector import TextDetector
    from .detection.loader import TextDetectorLoader
    from .detection.settings import TextDetectorSettings
    from .detection.weights import TEXT_DETECTION_WEIGHTS
    from .reading.loader import TextReaderLoader
    from .reading.presets import READER_PRESETS
    from .reading.reader import TextReader
    from .reading.settings import TextReaderSettings
    from .recognition.loader import TextRecognizerLoader
    from .recognition.recognizer import TextRecognizer
    from .recognition.settings import TextRecognizerSettings
    from .recognition.weights import TEXT_RECOGNITION_WEIGHTS
    from .visualization import ReadingStyle, ReadingVisualizer

_LAZY_MODULES: dict[str, str] = {
    "READER_PRESETS": f"{__name__}.reading.presets",
    "TEXT_DETECTION_WEIGHTS": f"{__name__}.detection.weights",
    "TEXT_RECOGNITION_WEIGHTS": f"{__name__}.recognition.weights",
    "ReadingStyle": f"{__name__}.visualization",
    "ReadingVisualizer": f"{__name__}.visualization",
    "TextDetector": f"{__name__}.detection.detector",
    "TextDetectorLoader": f"{__name__}.detection.loader",
    "TextDetectorSettings": f"{__name__}.detection.settings",
    "TextReader": f"{__name__}.reading.reader",
    "TextReaderLoader": f"{__name__}.reading.loader",
    "TextReaderSettings": f"{__name__}.reading.settings",
    "TextRecognizer": f"{__name__}.recognition.recognizer",
    "TextRecognizerLoader": f"{__name__}.recognition.loader",
    "TextRecognizerSettings": f"{__name__}.recognition.settings",
}


def __getattr__(name: str) -> object:
    if name not in _LAZY_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY_MODULES[name]), name)


__all__ = [
    "READER_PRESETS",
    "TEXT_DETECTION_WEIGHTS",
    "TEXT_RECOGNITION_WEIGHTS",
    "ReadingResult",
    "ReadingStyle",
    "ReadingVisualizer",
    "RecognizedTexts",
    "TextDetector",
    "TextDetectorBackend",
    "TextDetectorLoader",
    "TextDetectorSettings",
    "TextLine",
    "TextReader",
    "TextReaderLoader",
    "TextReaderSettings",
    "TextRecognizer",
    "TextRecognizerBackend",
    "TextRecognizerLoader",
    "TextRecognizerSettings",
    "TextRegions",
]
