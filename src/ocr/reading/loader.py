from model_downloader import ModelDownloader

from ..detection.loader import TextDetectorLoader
from ..recognition.loader import TextRecognizerLoader
from ..recognition.recognizer import TextRecognizer
from .reader import TextReader
from .settings import TextReaderSettings


class TextReaderLoader:
    """
    Loads the text reader of its settings.
    """

    @staticmethod
    def load(settings: TextReaderSettings, model_downloader: ModelDownloader | None = None) -> TextReader:
        """
        Load the models of a reader.

        Parameters
        ----------
        settings : TextReaderSettings
            The models and how they are used together.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and use policy; None takes ``ModelDownloader()``.

        Returns
        -------
        TextReader
            Loaded reader.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of any weights does not permit the intended use.
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown or invalid, or weights belong to another model.
        OSError
            If weights cannot be found.
        """
        horizontal: TextRecognizer = TextRecognizerLoader.load(settings.horizontal_recognizer, model_downloader)
        return TextReader(
            settings=settings,
            detector=TextDetectorLoader.load(settings.detector, model_downloader),
            horizontal_recognizer=horizontal,
            vertical_recognizer=(
                horizontal
                if settings.vertical_recognizer == settings.horizontal_recognizer
                else TextRecognizerLoader.load(settings.vertical_recognizer, model_downloader)
            ),
        )
