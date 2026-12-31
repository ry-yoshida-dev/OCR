"""The packaged presets, each naming a detector and two recognizers with the settings they run with."""

from dictconfig_handler import PresetCatalog

from .settings import TextReaderSettings

READER_PRESETS: PresetCatalog[TextReaderSettings] = PresetCatalog(TextReaderSettings, package="ocr", section="reader")
"""
The YAML presets under ``config``, by ``reader/<name>``.

``TextReaderLoader.load(READER_PRESETS.load("reader/japanese_small"))`` is the shortest way to a reader.
"""
