from model_downloader import ModelDownloader

from .detector import TextDetector
from .settings import TextDetectorSettings


class TextDetectorLoader:
    """
    Loads the text detector of its settings.
    """

    @staticmethod
    def load(settings: TextDetectorSettings, model_downloader: ModelDownloader | None = None) -> TextDetector:
        """
        Load a detector, checking the settings and the intended use before anything is downloaded.

        Parameters
        ----------
        settings : TextDetectorSettings
            Backend, weights and how the detector runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and use policy; None takes ``ModelDownloader()``.

        Returns
        -------
        TextDetector
            Loaded detector.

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
        return settings.backend.detector_class.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
