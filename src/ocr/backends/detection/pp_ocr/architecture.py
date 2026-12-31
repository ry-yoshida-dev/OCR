from enum import StrEnum

from transformers import PPOCRV6MediumDetForObjectDetection, PPOCRV6SmallDetForObjectDetection


class PpOcrDetectorArchitecture(StrEnum):
    """
    Networks of the PP-OCRv6 detectors, by the ``model_type`` their configuration states.

    Attributes
    ----------
    SMALL : str
        Network of the tiny and the small model.
    MEDIUM : str
        Network of the medium model.
    """

    SMALL = "pp_ocrv6_small_det"
    MEDIUM = "pp_ocrv6_medium_det"

    @property
    def model_class(self) -> type[PPOCRV6SmallDetForObjectDetection] | type[PPOCRV6MediumDetForObjectDetection]:
        """
        Class of the network.

        Returns
        -------
        type[PPOCRV6SmallDetForObjectDetection] | type[PPOCRV6MediumDetForObjectDetection]
            Class of ``transformers`` the checkpoint is loaded into.
        """
        match self:
            case PpOcrDetectorArchitecture.SMALL:
                return PPOCRV6SmallDetForObjectDetection
            case PpOcrDetectorArchitecture.MEDIUM:
                return PPOCRV6MediumDetForObjectDetection
