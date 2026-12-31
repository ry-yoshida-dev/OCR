from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backends.recognition.ndl.recognizer import NdlRecognizer
    from ..backends.recognition.pp_ocr.recognizer import PpOcrRecognizer


class TextRecognizerBackend(StrEnum):
    """
    Implementations ``TextRecognizerSettings`` chooses from, each with a folder in ``backends/recognition``.

    Attributes
    ----------
    PP_OCR : str
        Recognition models of PP-OCRv6, for 50 languages in horizontal lines.
    NDL : str
        Recognition models of the National Diet Library, for Japanese in vertical and horizontal lines.
    """

    PP_OCR = "pp_ocr"
    NDL = "ndl"

    @property
    def recognizer_class(self) -> type[PpOcrRecognizer] | type[NdlRecognizer]:
        """
        Recognizer of the backend, importing this backend only.

        Returns
        -------
        type[PpOcrRecognizer] | type[NdlRecognizer]
            The class, whose ``load`` takes the settings and a downloader.
        """
        match self:
            case TextRecognizerBackend.PP_OCR:
                from ..backends.recognition.pp_ocr.recognizer import PpOcrRecognizer

                return PpOcrRecognizer
            case TextRecognizerBackend.NDL:
                from ..backends.recognition.ndl.recognizer import NdlRecognizer

                return NdlRecognizer
