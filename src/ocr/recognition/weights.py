"""The weights every recognition backend offers, in one catalog."""

from model_downloader import ModelCatalog

from .backends.ndl.weights import NDL_WEIGHTS
from .backends.pp_ocr.weights import PP_OCR_RECOGNITION_WEIGHTS

TEXT_RECOGNITION_WEIGHTS: ModelCatalog = ModelCatalog(weights=(*NDL_WEIGHTS, *PP_OCR_RECOGNITION_WEIGHTS))
"""All recognition weights the presets name, with their pinned files, digests, license and origin."""
