"""The weights every detection backend offers, in one catalog."""

from model_downloader import ModelCatalog

from ..backends.detection.pp_ocr.weights import PP_OCR_DETECTION_WEIGHTS

TEXT_DETECTION_WEIGHTS: ModelCatalog = ModelCatalog(weights=PP_OCR_DETECTION_WEIGHTS)
"""All detection weights the presets name, with their pinned files, digests, license and origin."""
