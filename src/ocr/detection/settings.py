from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from .backend import TextDetectorBackend


@dataclass(frozen=True, kw_only=True)
class TextDetectorSettings:
    """
    Everything needed to load and run a text detector.

    Attributes
    ----------
    backend : TextDetectorBackend
        Implementation that runs the model.
    parameters : dict[str, object | None]
        Fields of the parameter dataclass of the backend; missing ones take their defaults.
    weights : WeightsSettings
        Weights to load: those of ``TEXT_DETECTION_WEIGHTS``, or others in the form the backend takes.
    execution : RuntimeSettings
        Device, precision and images per forward pass.
    """

    backend: TextDetectorBackend
    parameters: dict[str, object | None] = field(default_factory=dict, hash=False)
    weights: WeightsSettings
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
