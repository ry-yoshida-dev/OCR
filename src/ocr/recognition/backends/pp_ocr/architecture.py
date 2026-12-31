from enum import StrEnum

from transformers import PPOCRV6SmallRecForTextRecognition, PPOCRV6TinyRecForTextRecognition


class PpOcrRecognizerArchitecture(StrEnum):
    """
    Networks of the PP-OCRv6 recognizers, by the ``model_type`` their configuration states.

    Attributes
    ----------
    TINY : str
        Network of the tiny model.
    SMALL : str
        Network of the small and the medium model.
    """

    TINY = "pp_ocrv6_tiny_rec"
    SMALL = "pp_ocrv6_small_rec"

    @property
    def model_class(self) -> type[PPOCRV6TinyRecForTextRecognition] | type[PPOCRV6SmallRecForTextRecognition]:
        """
        Class of the network.

        Returns
        -------
        type[PPOCRV6TinyRecForTextRecognition] | type[PPOCRV6SmallRecForTextRecognition]
            Class of ``transformers`` the checkpoint is loaded into.
        """
        match self:
            case PpOcrRecognizerArchitecture.TINY:
                return PPOCRV6TinyRecForTextRecognition
            case PpOcrRecognizerArchitecture.SMALL:
                return PPOCRV6SmallRecForTextRecognition
