from dataclasses import dataclass
from pathlib import Path

from color.container import Hex
from image_drawing import HorizontalAlignment, LabelOverlapAvoidance, LabelPlacement, ScaledLength, VerticalAlignment


@dataclass(frozen=True, kw_only=True)
class ReadingStyle:
    """
    Appearance of drawn lines of text.

    Attributes
    ----------
    color : color.container.Hex
        Color of the outlines and label plates.
    text_color : color.container.Hex
        Color of the labels.
    outline_width : image_drawing.ScaledLength
        Width of the outlines, relative to the image.
    font_size : image_drawing.ScaledLength
        Size of the labels, relative to the image.
    label_placement : image_drawing.LabelPlacement
        Position of a label relative to the start of its line, and how labels avoid each other.
    font_path : str | None
        TrueType or OpenType font of the labels; None is Pillow's bundled font, which has no Japanese characters.
    font_index : int
        Face to load from a font collection such as a ``.ttc`` file.

    Raises
    ------
    FileNotFoundError
        If ``font_path`` does not exist.
    """

    color: Hex = Hex(value="#0a7cff")
    text_color: Hex = Hex(value="#ffffff")
    outline_width: ScaledLength = ScaledLength(ratio=0.0015, minimum=1)
    font_size: ScaledLength = ScaledLength(ratio=0.0105, minimum=12)
    label_placement: LabelPlacement = LabelPlacement(
        horizontal=HorizontalAlignment.LEFT,
        vertical=VerticalAlignment.TOP,
        avoidance=LabelOverlapAvoidance.ITERATED,
    )
    font_path: str | None = None
    font_index: int = 0

    def __post_init__(self) -> None:
        if self.font_path is not None and not Path(self.font_path).is_file():
            raise FileNotFoundError(f"font file not found: {self.font_path}")
