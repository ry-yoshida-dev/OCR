# pp_ocr

## Overview

PP-OCRv6 recognition.

## Components

| Component | Description |
| --------- | ----------- |
| [architecture.py](./architecture.py) | Networks by the model type of a checkpoint. |
| [parameters.py](./parameters.py) | Limits of the line width. |
| [recognizer.py](./recognizer.py) | `PpOcrRecognizer`. |
| [text_decoder.py](./text_decoder.py) | Text from the class of every step. |
| [weights.py](./weights.py) | Pinned checkpoints. |
