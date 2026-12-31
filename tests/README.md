# tests

## Overview

Unit tests. `--run-pretrained` also downloads and runs the models of every preset.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The option `--run-pretrained`. |
| [fixed_runtime.py](./fixed_runtime.py) | Model with scripted answers. |
| [region_factory.py](./region_factory.py) | Regions from boxes. |
| [test_ndl_recognizer.py](./test_ndl_recognizer.py) | NDL recognition. |
| [test_pp_ocr_detector.py](./test_pp_ocr_detector.py) | PP-OCR detection. |
| [test_pp_ocr_recognizer.py](./test_pp_ocr_recognizer.py) | PP-OCR recognition. |
| [test_reader.py](./test_reader.py) | Reader, drawing and presets. |
| [test_reading_order.py](./test_reading_order.py) | Reading order. |
| [test_region_cropper.py](./test_region_cropper.py) | Cropping. |
| [test_results.py](./test_results.py) | Results. |
