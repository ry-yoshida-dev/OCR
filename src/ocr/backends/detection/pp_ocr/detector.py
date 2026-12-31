from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import ClassVar, override

import cv2
import numpy as np
import torch
from array_type import Float32Array, UInt8Array
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader

from ....detection.detector import TextDetector
from ....detection.settings import TextDetectorSettings
from ....detection.weights import TEXT_DETECTION_WEIGHTS
from ....results import TextRegions
from ...score_module import ScoreModule
from .architecture import PpOcrDetectorArchitecture
from .input_sizer import InputSizer
from .parameters import PpOcrDetectorParameters
from .region_extractor import RegionExtractor


@dataclass(frozen=True, eq=False, kw_only=True)
class PpOcrDetector(TextDetector):
    """
    Detector of the ``pp_ocr`` backend.

    Attributes
    ----------
    parameters : PpOcrDetectorParameters
        Parameters of the settings.
    model : ModelRuntime
        The network, from images of shape (B, 3, H, W) to text scores of shape (B, 1, H, W).
    """

    parameters: PpOcrDetectorParameters
    model: ModelRuntime
    # The network was trained on BGR images with the ImageNet statistics of RGB ones, in this order.
    MEAN: ClassVar[tuple[float, float, float]] = (0.485, 0.456, 0.406)
    STANDARD_DEVIATION: ClassVar[tuple[float, float, float]] = (0.229, 0.224, 0.225)

    @classmethod
    def load(cls, settings: TextDetectorSettings, model_downloader: ModelDownloader) -> "PpOcrDetector":
        """
        Load the checkpoint ``settings.weights`` names, a ``transformers`` folder or Hub repository.

        Parameters
        ----------
        settings : TextDetectorSettings
            Settings with ``backend: pp_ocr``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        PpOcrDetector
            Loaded detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If a parameter is invalid, ``runtime`` is not ``pytorch``, or the checkpoint is no PP-OCRv6 detector.
        OSError
            If the checkpoint cannot be found.
        """
        parameters: PpOcrDetectorParameters = DataclassInitializer.build(PpOcrDetectorParameters, settings.parameters)
        if settings.execution.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"pp_ocr runs in PyTorch only. got runtime {settings.execution.runtime.value}")
        location: TransformersLocation = model_downloader.locate(TEXT_DETECTION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        architecture: PpOcrDetectorArchitecture = PpOcrDetectorArchitecture(loader.load_model_type())
        return cls(
            settings=settings,
            license=location.license,
            parameters=parameters,
            model=TorchModelRuntime(
                ScoreModule(loader.load_model(architecture.model_class)),
                TorchDevicePlacement(settings.execution.device, settings.execution.precision),
                ScoreModule.INPUT_NAMES,
                ScoreModule.OUTPUT_NAMES,
            ),
        )

    @override
    def _detect(self, images: Sequence[UInt8Array]) -> list[TextRegions]:
        sizer: InputSizer = InputSizer(parameters=self.parameters)
        extractor: RegionExtractor = RegionExtractor(parameters=self.parameters)
        image_sizes: list[ImageSize] = [ImageSize(width=image.shape[1], height=image.shape[0]) for image in images]
        rows_of_size: dict[ImageSize, list[int]] = {}
        for row, image_size in enumerate(image_sizes):
            rows_of_size.setdefault(sizer.input_size(image_size), []).append(row)
        found: dict[int, TextRegions] = {}
        for input_size, rows in rows_of_size.items():
            for batch in batched(rows, self.settings.execution.batch_size):
                scores: Float32Array = self._scores([images[row] for row in batch], input_size)
                for row, image_scores in zip(batch, scores, strict=True):
                    found[row] = extractor.extract(image_scores, image_sizes[row])
        return [found[row] for row in range(len(images))]

    def _scores(self, images: Sequence[UInt8Array], input_size: ImageSize) -> Float32Array:
        resized: UInt8Array = np.stack(
            [
                cv2.resize(image, (input_size.width, input_size.height), interpolation=cv2.INTER_LINEAR)
                for image in images
            ]
        ).astype(np.uint8)
        values: Float32Array = resized[..., ::-1].astype(np.float32) / 255.0
        values -= np.array(self.MEAN, dtype=np.float32)
        values /= np.array(self.STANDARD_DEVIATION, dtype=np.float32)
        (scores,) = self.model.run_tensors(
            {ScoreModule.INPUT_NAMES[0]: torch.from_numpy(values.transpose(0, 3, 1, 2).copy())}
        ).values()
        host: Float32Array = scores[:, 0].float().cpu().numpy()
        return host
