from enum import StrEnum


class SideLimit(StrEnum):
    """
    Which side of an image ``limited_side`` applies to.

    Attributes
    ----------
    SHORTEST : str
        Images whose shorter side is below the limit are enlarged to it.
    LONGEST : str
        Images whose longer side is above the limit are shrunk to it.
    """

    SHORTEST = "shortest"
    LONGEST = "longest"
