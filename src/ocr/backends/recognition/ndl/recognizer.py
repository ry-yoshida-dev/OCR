from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, override

import cv2
import numpy as np
from array_type import Float32Array, Int64Array, UInt8Array
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import ModelRuntime, RuntimeKind
from model_downloader import DownloadedModel, ModelDownloader

from ....recognition.recognizer import TextRecognizer
from ....recognition.settings import TextRecognizerSettings
from ....recognition.weights import TEXT_RECOGNITION_WEIGHTS
from ....results import RecognizedTexts
from .character_set import CharacterSet
from .input_size_reader import InputSizeReader
from .parameters import NdlRecognizerParameters
from .spacing_cleaner import SpacingCleaner


@dataclass(frozen=True, eq=False, kw_only=True)
class NdlRecognizer(TextRecognizer):
    """
    Recognizer of the ``ndl`` backend, whose files take one line at a time.

    Attributes
    ----------
    parameters : NdlRecognizerParameters
        Parameters of the settings.
    model : ModelRuntime
        The network, from one image of shape (1, 3, H, W) to class scores of shape (1, T, K).
    input_size : ImageSize
        Size of the images.
    characters : tuple[str, ...]
        Characters of the classes after the first, which ends the text.
    """

    parameters: NdlRecognizerParameters
    model: ModelRuntime
    input_size: ImageSize
    characters: tuple[str, ...]
    END: ClassVar[int] = 0

    @classmethod
    def load(cls, settings: TextRecognizerSettings, model_downloader: ModelDownloader) -> "NdlRecognizer":
        """
        Open the ONNX file ``settings.weights`` names.

        A file of one's own needs ``NDLmoji.yaml``, the characters, next to it.

        Parameters
        ----------
        settings : TextRecognizerSettings
            Settings with ``backend: ndl``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        NdlRecognizer
            Loaded recognizer.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license does not permit the intended use.
        ValueError
            If a parameter is invalid, ``runtime`` is not ``onnx``, or the model and the characters do not match.
        FileNotFoundError
            If the weights are neither in the catalog nor a file.
        """
        parameters: NdlRecognizerParameters = DataclassInitializer.build(NdlRecognizerParameters, settings.parameters)
        if settings.execution.runtime is not RuntimeKind.ONNX:
            raise ValueError(f"ndl runs in ONNX Runtime only. got runtime {settings.execution.runtime.value}")
        name: str = settings.weights.name
        additional_files: tuple[str, ...] = (
            () if name in TEXT_RECOGNITION_WEIGHTS else (str(Path(name).with_name("NDLmoji.yaml")),)
        )
        files: DownloadedModel = model_downloader.resolve(
            TEXT_RECOGNITION_WEIGHTS, settings.weights, additional_files=additional_files
        )
        return cls(
            settings=replace(settings, execution=replace(settings.execution, batch_size=1)),
            license=files.license,
            parameters=parameters,
            model=settings.execution.open_model(files.weights_path.parent, files.weights_path.name),
            input_size=InputSizeReader.read(files.weights_path),
            characters=CharacterSet.read(files.additional_file_paths[0]),
        )

    @override
    def _recognize(self, pictures: Sequence[UInt8Array]) -> RecognizedTexts:
        texts: list[str] = []
        confidences: list[float] = []
        for picture in pictures:
            text, confidence = self._read(picture)
            texts.append(text)
            confidences.append(confidence)
        return RecognizedTexts(texts=tuple(texts), confidences=np.array(confidences, dtype=np.float32))

    def _read(self, picture: UInt8Array) -> tuple[str, float]:
        resized: np.ndarray = cv2.resize(
            picture, (self.input_size.width, self.input_size.height), interpolation=cv2.INTER_LINEAR
        )
        values: Float32Array = resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        (outputs,) = self.model.run({self.model.input_names[0]: values[None].copy()}).values()
        scores: Float32Array = outputs[0].astype(np.float32)
        if scores.shape[1] != len(self.characters) + 1:
            raise ValueError(f"the model has {scores.shape[1] - 1} characters but {len(self.characters)} are named.")
        classes: Int64Array = scores.argmax(axis=1).astype(np.int64)
        ends: Int64Array = np.flatnonzero(classes == self.END).astype(np.int64)
        length: int = int(ends[0]) if len(ends) else len(classes)
        if length == 0:
            return "", 0.0
        best: Float32Array = scores[:length].max(axis=1, keepdims=True)
        # The softmax of the best class: one over the sum of the exponentials relative to it.
        probabilities: Float32Array = (1.0 / np.exp(scores[:length] - best).sum(axis=1)).astype(np.float32)
        indices: list[int] = classes[:length].tolist()
        text: str = "".join(self.characters[index - 1] for index in indices)
        if self.parameters.is_punctuation_spacing_removed:
            text = SpacingCleaner.clean(text)
        return text, float(probabilities.mean())
