from pathlib import Path

from image_tools import ImageSize


class InputSizeReader:
    """
    Reads the size of the images an ONNX file takes.
    """

    @staticmethod
    def read(path: Path) -> ImageSize:
        """
        Read the size from the first input of a file.

        Parameters
        ----------
        path : Path
            ONNX file.

        Returns
        -------
        ImageSize
            Size of the images.

        Raises
        ------
        ValueError
            If the file does not fix the size.
        """
        import onnx

        sides: list[int] = [
            side.dim_value
            for images in onnx.load(path, load_external_data=False).graph.input[:1]
            for side in images.type.tensor_type.shape.dim
        ]
        if len(sides) != 4 or min(sides[2:]) <= 0:
            raise ValueError(f"{path.name} must take images of a fixed size. got {sides}")
        return ImageSize(width=sides[3], height=sides[2])
