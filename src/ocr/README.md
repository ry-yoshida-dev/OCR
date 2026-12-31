# ocr

## Overview

Package that finds, reads and orders the text of images.

## Components

| Component | Description |
| --------- | ----------- |
| [detection/](./detection/) | Finds the lines of text: the interface, its settings and the catalog of weights. |
| [recognition/](./recognition/) | Reads pictures of single lines: the interface, its settings and the catalog of weights. |
| [reading/](./reading/) | Combines a detector and two recognizers into a reader of whole images. |
| [preprocessing/](./preprocessing/) | Images as RGB arrays, and regions cut out of them. |
| [postprocessing/](./postprocessing/) | Reading order of the lines. |
| [backends/](./backends/) | Implementations of the detectors and recognizers, one folder each. |
| [results/](./results/) | Regions, texts and lines. |
| [visualization/](./visualization/) | Draws results over images. |
| [config/](./config/) | YAML presets. |
