# detection

## Overview

Finds the lines of text in images without reading them.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `TextDetectorBackend`, the choice of implementation. |
| [backends/](./backends/) | One folder per implementation. |
| [detector.py](./detector.py) | `TextDetector`, the interface of every detector. |
| [loader.py](./loader.py) | `TextDetectorLoader`, which loads the detector of its settings. |
| [settings.py](./settings.py) | `TextDetectorSettings`. |
| [weights.py](./weights.py) | `TEXT_DETECTION_WEIGHTS`, the catalog of weights. |
