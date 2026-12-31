# ocr

## Overview

Package that finds, reads and orders the text of images.

## Components

| Component | Description |
| --------- | ----------- |
| [detection/](./detection/) | Finds the lines of text. |
| [recognition/](./recognition/) | Reads pictures of single lines. |
| [reading/](./reading/) | Combines a detector and two recognizers into a reader of whole images. |
| [preprocessing/](./preprocessing/) | Images as RGB arrays, and regions cut out of them. |
| [postprocessing/](./postprocessing/) | Reading order of the lines. |
| [networks/](./networks/) | PyTorch module shared by the PP-OCR backends. |
| [results/](./results/) | Regions, texts and lines. |
| [visualization/](./visualization/) | Draws results over images. |
| [config/](./config/) | YAML presets. |
