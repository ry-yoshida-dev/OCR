from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import override

import torch
from inference_engine import Array, ModelRuntime


@dataclass(frozen=True, eq=False)
class FixedRuntime(ModelRuntime):
    """A model answering with a function of its input, which keeps the inputs it was given."""

    answer: Callable[[torch.Tensor], torch.Tensor]
    inputs: list[torch.Tensor] = field(default_factory=list[torch.Tensor])

    @property
    @override
    def input_names(self) -> tuple[str, ...]:
        return ("pixel_values",)

    @property
    @override
    def output_names(self) -> tuple[str, ...]:
        return ("scores",)

    @property
    @override
    def tensor_device(self) -> torch.device:
        return torch.device("cpu")

    @override
    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        (values,) = inputs.values()
        self.inputs.append(values)
        return {"scores": self.answer(values)}

    @override
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        outputs: dict[str, torch.Tensor] = self.run_tensors({k: torch.from_numpy(v) for k, v in inputs.items()})
        return {name: self.to_array(values) for name, values in outputs.items()}
