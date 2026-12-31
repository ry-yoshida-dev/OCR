from pathlib import Path
from typing import ClassVar

from omegaconf import DictConfig, OmegaConf


class CharacterSet:
    """
    Reads the characters of the NDL models from the configuration file published with them.
    """

    KEY: ClassVar[str] = "model.charset_test"

    @classmethod
    def read(cls, path: Path) -> tuple[str, ...]:
        """
        Read the characters.

        Parameters
        ----------
        path : Path
            The file ``NDLmoji.yaml``.

        Returns
        -------
        tuple[str, ...]
            Characters in the order of the classes of the models, which start after the end of the text.

        Raises
        ------
        ValueError
            If the file holds no characters.
        """
        config: object = OmegaConf.load(path)
        characters: object = OmegaConf.select(config, cls.KEY) if isinstance(config, DictConfig) else None
        if not isinstance(characters, str) or not characters:
            raise ValueError(f"{path} holds no characters under {cls.KEY}.")
        return tuple(characters)
