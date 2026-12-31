# pp_ocr

## Overview

PP-OCRv6 detection, by differentiable binarization.

## Components

| Component | Description |
| --------- | ----------- |
| [architecture.py](./architecture.py) | Networks by the model type of a checkpoint. |
| [detector.py](./detector.py) | `PpOcrDetector`. |
| [input_sizer.py](./input_sizer.py) | Size an image is resized to. |
| [parameters.py](./parameters.py) | Limits and thresholds. |
| [region_extractor.py](./region_extractor.py) | Regions from the map of text scores. |
| [side_limit.py](./side_limit.py) | Which side of an image is limited. |
| [weights.py](./weights.py) | Pinned checkpoints. |
