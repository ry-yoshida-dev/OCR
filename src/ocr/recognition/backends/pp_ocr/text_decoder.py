from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import BoolArray, Float32Array, Int64Array

from ....results import RecognizedTexts


@dataclass(frozen=True, eq=False, kw_only=True)
class TextDecoder:
    """
    Reads the text out of connectionist temporal classification outputs: repeated characters count once, blanks not.

    Attributes
    ----------
    characters : tuple[str, ...]
        Character of every class, the first being the blank.
    """

    characters: tuple[str, ...]
    BLANK: ClassVar[int] = 0

    def decode(self, classes: Int64Array, confidences: Float32Array) -> RecognizedTexts:
        """
        Decode a batch.

        Parameters
        ----------
        classes : Int64Array
            Most probable class of every step, shape (B, T).
        confidences : Float32Array
            Its probability, shape (B, T).

        Returns
        -------
        RecognizedTexts
            Text of every line.
        """
        is_kept: BoolArray = classes != self.BLANK
        is_kept[:, 1:] &= classes[:, 1:] != classes[:, :-1]
        counts: Int64Array = is_kept.sum(axis=1, dtype=np.int64)
        sums: Float32Array = np.where(is_kept, confidences, 0.0).sum(axis=1, dtype=np.float32)
        rows: list[list[int]] = [row[is_row_kept].tolist() for row, is_row_kept in zip(classes, is_kept, strict=True)]
        return RecognizedTexts(
            texts=tuple("".join(self.characters[index] for index in row) for row in rows),
            confidences=(sums / np.maximum(counts, 1)).astype(np.float32),
        )
