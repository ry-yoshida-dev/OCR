from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class NdlRecognizerParameters:
    """
    The ``parameters`` section of ``TextRecognizerSettings`` with ``backend: ndl``.

    Attributes
    ----------
    is_punctuation_spacing_removed : bool
        Whether spaces between Japanese text and punctuation or brackets are dropped. The models were trained on
        typeset pages and read the gap after a comma as a space.
    """

    is_punctuation_spacing_removed: bool = True
