from dataclasses import dataclass

from array_type import Float32Array


@dataclass(frozen=True, eq=False, kw_only=True)
class RecognizedTexts:
    """
    What a recognizer read in pictures of single lines of text.

    Attributes
    ----------
    texts : tuple[str, ...]
        Text of each picture, empty where nothing was read.
    confidences : Float32Array
        Mean confidence of the characters of each text, in ``[0, 1]``, shape (N,); 0 for an empty text.

    Raises
    ------
    ValueError
        If the numbers of texts and confidences differ.
    """

    texts: tuple[str, ...]
    confidences: Float32Array

    def __post_init__(self) -> None:
        if self.confidences.shape != (len(self.texts),):
            raise ValueError(f"confidences must have shape ({len(self.texts)},). got {self.confidences.shape}")

    def __len__(self) -> int:
        return len(self.texts)
