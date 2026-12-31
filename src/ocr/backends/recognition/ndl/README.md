# ndl

## Overview

Recognition models of NDLOCR-Lite.

## Components

| Component | Description |
| --------- | ----------- |
| [character_set.py](./character_set.py) | Characters the models know. |
| [input_size_reader.py](./input_size_reader.py) | Image size an ONNX file takes. |
| [parameters.py](./parameters.py) | Handling of spaces. |
| [recognizer.py](./recognizer.py) | `NdlRecognizer`. |
| [spacing_cleaner.py](./spacing_cleaner.py) | Drops the spaces around Japanese punctuation. |
| [weights.py](./weights.py) | Pinned ONNX files. |
