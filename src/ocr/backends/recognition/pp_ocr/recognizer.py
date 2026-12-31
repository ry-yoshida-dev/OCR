import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import ClassVar, override

import cv2
import numpy as np
import torch
from array_type import Float32Array, UInt8Array
from dataclass_initializer import DataclassInitializer
from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader

from ....recognition.recognizer import TextRecognizer
from ....recognition.settings import TextRecognizerSettings
from ....recognition.weights import TEXT_RECOGNITION_WEIGHTS
from ....results import RecognizedTexts
from ...score_module import ScoreModule
from .architecture import PpOcrRecognizerArchitecture
from .parameters import PpOcrRecognizerParameters
from .text_decoder import TextDecoder


@dataclass(frozen=True, eq=False, kw_only=True)
class PpOcrRecognizer(TextRecognizer):
    """
    Recognizer of the ``pp_ocr`` backend.

    Lines keep their aspect ratio and are padded to the widest of their batch, as PaddleOCR does; the image processor of
    ``transformers`` stretches them to it instead. Lines of similar length are read together to keep padding short.

    Attributes
    ----------
    parameters : PpOcrRecognizerParameters
        Parameters of the settings.
    model : ModelRuntime
        The network, from images of shape (B, 3, 48, W) to class probabilities of shape (B, T, K).
    decoder : TextDecoder
        Decoder with the characters of the checkpoint.
    """

    parameters: PpOcrRecognizerParameters
    model: ModelRuntime
    decoder: TextDecoder
    HEIGHT: ClassVar[int] = 48

    @classmethod
    def load(cls, settings: TextRecognizerSettings, model_downloader: ModelDownloader) -> "PpOcrRecognizer":
        """
        Load the checkpoint ``settings.weights`` names, a ``transformers`` folder or Hub repository.

        Parameters
        ----------
        settings : TextRecognizerSettings
            Settings with ``backend: pp_ocr``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        PpOcrRecognizer
            Loaded recognizer.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If a parameter is invalid, ``runtime`` is not ``pytorch``, or the checkpoint is no PP-OCRv6 recognizer or
            names no characters.
        OSError
            If the checkpoint cannot be found.
        """
        parameters: PpOcrRecognizerParameters = DataclassInitializer.build(
            PpOcrRecognizerParameters, settings.parameters
        )
        if settings.execution.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"pp_ocr runs in PyTorch only. got runtime {settings.execution.runtime.value}")
        location: TransformersLocation = model_downloader.locate(TEXT_RECOGNITION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        architecture: PpOcrRecognizerArchitecture = PpOcrRecognizerArchitecture(loader.load_model_type())
        characters: list[str] = list(getattr(loader.load_image_processor(), "character_list", ()))
        if not characters:
            raise ValueError(f"{loader.location} names no characters in the configuration of its image processor.")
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
            decoder=TextDecoder(characters=tuple(characters)),
        )

    @override
    def _recognize(self, pictures: Sequence[UInt8Array]) -> RecognizedTexts:
        widths: list[int] = [
            min(max(1, math.ceil(self.HEIGHT * picture.shape[1] / picture.shape[0])), self.parameters.maximum_width)
            for picture in pictures
        ]
        texts: dict[int, str] = {}
        confidences: Float32Array = np.zeros(len(pictures), dtype=np.float32)
        for batch in batched(sorted(range(len(pictures)), key=widths.__getitem__), self.settings.execution.batch_size):
            lines: RecognizedTexts = self._read([pictures[row] for row in batch], [widths[row] for row in batch])
            texts.update(zip(batch, lines.texts, strict=True))
            confidences[list(batch)] = lines.confidences
        return RecognizedTexts(texts=tuple(texts[row] for row in range(len(pictures))), confidences=confidences)

    def _read(self, pictures: Sequence[UInt8Array], widths: Sequence[int]) -> RecognizedTexts:
        # Zero, the padding, is medium gray after normalization.
        inputs: Float32Array = np.zeros(
            (len(pictures), 3, self.HEIGHT, max(self.parameters.minimum_width, *widths)), dtype=np.float32
        )
        for values, picture, width in zip(inputs, pictures, widths, strict=True):
            resized: np.ndarray = cv2.resize(picture, (width, self.HEIGHT), interpolation=cv2.INTER_LINEAR)
            values[:, :, :width] = resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        (probabilities,) = self.model.run_tensors({ScoreModule.INPUT_NAMES[0]: torch.from_numpy(inputs)}).values()
        if probabilities.shape[2] != len(self.decoder.characters):
            raise ValueError(
                f"the model has {probabilities.shape[2]} classes but {len(self.decoder.characters)} characters."
            )
        confidences, classes = probabilities.float().max(dim=2)
        return self.decoder.decode(classes.cpu().numpy(), confidences.cpu().numpy())
