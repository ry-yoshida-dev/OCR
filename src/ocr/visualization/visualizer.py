from dataclasses import dataclass, field
from pathlib import Path

from image_drawing import Canvas, FreeTypeTextRasterizer, LabelPlateStyle, LabelStyle, LabelTextStyle, PolygonStyle
from PIL import Image

from ..results import ReadingResult
from .style import ReadingStyle


@dataclass(frozen=True, kw_only=True)
class ReadingVisualizer:
    """
    Draws the lines read in an image over it, each with its place in the reading order and its text.

    Attributes
    ----------
    style : ReadingStyle
        Appearance.
    """

    style: ReadingStyle = field(default_factory=ReadingStyle)

    def draw(self, image: Image.Image, result: ReadingResult) -> Image.Image:
        """
        Draw a result.

        Parameters
        ----------
        image : PIL.Image.Image
            RGB image the result was read in.
        result : ReadingResult
            The lines.

        Returns
        -------
        PIL.Image.Image
            A new image.

        Raises
        ------
        ValueError
            If the image has another size than the one the result was read in.
        """
        size: tuple[int, int] = (result.regions.image_size.width, result.regions.image_size.height)
        if image.size != size:
            raise ValueError(f"the result was read in an image of size {size}. got {image.size}")
        style: ReadingStyle = self.style
        canvas: Canvas[Image.Image] = Canvas.open(image)
        canvas.draw_polygons(
            list(result.regions),
            PolygonStyle(color=style.color, thickness=style.outline_width.image_pixels(*size), fill_opacity=0.0),
        )
        canvas.draw_labels(
            [f"{index} {text}" for index, text in enumerate(result.recognized.texts, start=1)],
            result.regions.corners[:, 0],
            LabelStyle(
                rasterizer=FreeTypeTextRasterizer(
                    font_path=None if style.font_path is None else Path(style.font_path),
                    font_index=style.font_index,
                    size=style.font_size.image_pixels(*size),
                ),
                text=LabelTextStyle(color=style.text_color),
                plate=LabelPlateStyle(color=style.color),
                placement=style.label_placement,
            ),
        )
        return canvas.render()
