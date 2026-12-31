from model_downloader import ModelDownloader

from .recognizer import TextRecognizer
from .settings import TextRecognizerSettings


class TextRecognizerLoader:
    """
    Loads the text recognizer of its settings.
    """

    @staticmethod
    def load(settings: TextRecognizerSettings, model_downloader: ModelDownloader | None = None) -> TextRecognizer:
        """
        Load a recognizer, checking the settings and the intended use before anything is downloaded.

        Parameters
        ----------
        settings : TextRecognizerSettings
            Backend, weights and how the recognizer runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and use policy; None takes ``ModelDownloader()``.

        Returns
        -------
        TextRecognizer
            Loaded recognizer.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights does not permit the intended use.
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown or invalid, or the weights belong to another model.
        OSError
            If the weights cannot be found.
        """
        return settings.backend.recognizer_class.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
