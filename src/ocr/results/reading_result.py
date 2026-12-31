from collections.abc import Iterator
from dataclasses import dataclass

from array_type import BoolArray, Int64Array

from .recognized_texts import RecognizedTexts
from .text_line import TextLine
from .text_regions import TextRegions


@dataclass(frozen=True, eq=False, kw_only=True)
class ReadingResult:
    """
    The text of one image, line by line in reading order.

    Attributes
    ----------
    regions : TextRegions
        Where the lines are.
    recognized : RecognizedTexts
        What they say.
    is_vertical : BoolArray
        Whether each line was read from top to bottom, shape (N,).

    Raises
    ------
    ValueError
        If the numbers of lines differ.
    """

    regions: TextRegions
    recognized: RecognizedTexts
    is_vertical: BoolArray

    def __post_init__(self) -> None:
        if not len(self.regions) == len(self.recognized) == len(self.is_vertical):
            raise ValueError(
                "regions, recognized and is_vertical must have the same length. "
                + f"got {len(self.regions)}, {len(self.recognized)}, {len(self.is_vertical)}"
            )

    def __len__(self) -> int:
        return len(self.regions)

    def __iter__(self) -> Iterator[TextLine]:
        return (self[index] for index in range(len(self)))

    def __getitem__(self, index: int) -> TextLine:
        return TextLine(
            text=self.recognized.texts[index],
            confidence=float(self.recognized.confidences[index]),
            region_confidence=float(self.regions.confidences[index]),
            corners=self.regions.corners[index],
            is_vertical=bool(self.is_vertical[index]),
        )

    @property
    def text(self) -> str:
        """
        The whole text.

        Returns
        -------
        str
            Lines in reading order, separated by line breaks.
        """
        return "\n".join(self.recognized.texts)

    def select(self, rows: Int64Array) -> "ReadingResult":
        """
        Keep some lines, or reorder them.

        Parameters
        ----------
        rows : Int64Array
            Indices of the lines in their new order.

        Returns
        -------
        ReadingResult
            The chosen lines.
        """
        kept: list[int] = rows.tolist()
        return ReadingResult(
            regions=self.regions.select(rows),
            recognized=RecognizedTexts(
                texts=tuple(self.recognized.texts[row] for row in kept),
                confidences=self.recognized.confidences[rows],
            ),
            is_vertical=self.is_vertical[rows],
        )
