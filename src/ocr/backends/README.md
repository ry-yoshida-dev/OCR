# backends

## Overview

Implementations of the detectors and recognizers, which `detection/` and `recognition/` choose from.

## Components

| Component | Description |
| --------- | ----------- |
| [detection/](./detection/) | Implementations of `TextDetector`. |
| [recognition/](./recognition/) | Implementations of `TextRecognizer`. |
| [score_module.py](./score_module.py) | A `transformers` model reduced to its scores, shared by the PP-OCR detector and recognizer. |
