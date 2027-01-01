# tests

## Overview

Unit tests. `--run-pretrained` also downloads and runs the models of every preset.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The option `--run-pretrained`. |
| [checkpoints.py](./checkpoints.py) | Small models of random weights in the published file formats. |
| [fixed_runtime.py](./fixed_runtime.py) | Model with scripted answers. |
| [region_factory.py](./region_factory.py) | Regions from boxes. |
| [test_loading.py](./test_loading.py) | Loading of every backend from local files. |
| [test_ndl_recognizer.py](./test_ndl_recognizer.py) | NDL recognition. |
| [test_pp_ocr_detector.py](./test_pp_ocr_detector.py) | PP-OCR detection. |
| [test_pp_ocr_recognizer.py](./test_pp_ocr_recognizer.py) | PP-OCR recognition. |
| [test_reader.py](./test_reader.py) | Reader, drawing and presets. |
| [test_reading_order.py](./test_reading_order.py) | Reading order. |
| [test_region_cropper.py](./test_region_cropper.py) | Cropping. |
| [test_rgb_image_converter.py](./test_rgb_image_converter.py) | Conversion of images to RGB arrays. |
| [test_results.py](./test_results.py) | Results. |
| [test_settings.py](./test_settings.py) | Checks of settings and parameters, and the public names. |
