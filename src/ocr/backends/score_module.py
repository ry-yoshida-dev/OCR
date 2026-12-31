from collections.abc import Mapping
from typing import ClassVar

import torch


class ScoreModule(torch.nn.Module):
    """
    A PP-OCR model of ``transformers`` reduced to one input and its scores, which it calls ``last_hidden_state``.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values",)
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("last_hidden_state",)

    def __init__(self, model: torch.nn.Module) -> None:
        """
        Parameters
        ----------
        model : torch.nn.Module
            Model taking ``pixel_values`` and returning ``last_hidden_state`` by name.
        """
        super().__init__()
        self.model: torch.nn.Module = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Score a batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Prepared images of one size, shape (B, 3, H, W).

        Returns
        -------
        torch.Tensor
            Scores of the model, each in ``[0, 1]``.
        """
        outputs: Mapping[str, torch.Tensor] = self.model(pixel_values=pixel_values)
        return outputs["last_hidden_state"]
