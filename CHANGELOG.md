# Changelog

## [Unreleased]

## [0.2.0] - 2026-12-31

### Changed

- ModelDownloader 0.8.0 is needed, whose declaration of weights is not compatible with earlier versions.
- The implementations are in `ocr.backends.detection` and `ocr.backends.recognition`, in place of folders of their own under `ocr.detection` and `ocr.recognition`.

## [0.1.0] - 2026-12-31

### Added

- Text detection with PP-OCRv6, recognition with PP-OCRv6 and the models of the National Diet Library, and a reader combining them for horizontal and vertical text.
