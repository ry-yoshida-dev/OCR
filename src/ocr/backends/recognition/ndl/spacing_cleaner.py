import re
from typing import ClassVar


class SpacingCleaner:
    """
    Drops the spaces Japanese typesetting leaves around punctuation, which are no characters of the text.
    """

    MARKS: ClassVar[str] = "、。，．・：；！？!?,.「」『』（）()〔〕［］【】〈〉《》"
    SPACING: ClassVar[re.Pattern[str]] = re.compile(
        rf"(?<=[{re.escape(MARKS)}]) +(?=[^\x00-\x7f])|(?<=[^\x00-\x7f]) +(?=[{re.escape(MARKS)}])"
    )

    @classmethod
    def clean(cls, text: str) -> str:
        """
        Drop spaces with a mark on one side and a character outside ASCII on the other.

        Parameters
        ----------
        text : str
            Text of one line.

        Returns
        -------
        str
            The text; spaces between words, also of English in brackets, stay.
        """
        return cls.SPACING.sub("", text)
