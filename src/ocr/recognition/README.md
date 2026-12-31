# recognition

## Overview

Reads pictures of single lines of text.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `TextRecognizerBackend`, the choice of implementation. |
| [backends/](./backends/) | One folder per implementation. |
| [loader.py](./loader.py) | `TextRecognizerLoader`, which loads the recognizer of its settings. |
| [recognizer.py](./recognizer.py) | `TextRecognizer`, the interface of every recognizer. |
| [settings.py](./settings.py) | `TextRecognizerSettings`. |
| [weights.py](./weights.py) | `TEXT_RECOGNITION_WEIGHTS`, the catalog of weights. |
