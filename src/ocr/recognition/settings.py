from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from .backend import TextRecognizerBackend


@dataclass(frozen=True, kw_only=True)
class TextRecognizerSettings:
    """
    Everything needed to load and run a text recognizer.

    Attributes
    ----------
    backend : TextRecognizerBackend
        Implementation that runs the model.
    parameters : dict[str, object | None]
        Fields of the parameter dataclass of the backend; missing ones take their defaults.
    weights : WeightsSettings
        Weights to load: those of ``TEXT_RECOGNITION_WEIGHTS``, or others in the form the backend takes.
    execution : RuntimeSettings
        Device, precision and lines per forward pass.
    """

    backend: TextRecognizerBackend
    parameters: dict[str, object | None] = field(default_factory=dict, hash=False)
    weights: WeightsSettings
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
