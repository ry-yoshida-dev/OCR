from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backends.detection.pp_ocr.detector import PpOcrDetector


class TextDetectorBackend(StrEnum):
    """
    Implementations ``TextDetectorSettings`` chooses from, each with a folder in ``backends/detection``.

    Attributes
    ----------
    PP_OCR : str
        Detection models of PP-OCRv6, which mark the pixels of text lines.
    """

    PP_OCR = "pp_ocr"

    @property
    def detector_class(self) -> type[PpOcrDetector]:
        """
        Detector of the backend, importing this backend only.

        Returns
        -------
        type[PpOcrDetector]
            The class, whose ``load`` takes the settings and a downloader.
        """
        match self:
            case TextDetectorBackend.PP_OCR:
                from ..backends.detection.pp_ocr.detector import PpOcrDetector

                return PpOcrDetector
