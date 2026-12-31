# OCR

## Overview

`ocr` reads the text of images, horizontal and vertical. A detector finds the lines, a recognizer reads each, and the lines are put in reading order. Detection and recognition also work on their own, and every model is chosen by configuration.

| Backend | Used for | Models | Languages | Runs in | License of the weights |
| ------- | -------- | ------ | --------- | ------- | ---------------------- |
| `pp_ocr` | Detection | [PP-OCRv6](https://github.com/PaddlePaddle/PaddleOCR) tiny, small, medium | Any script | PyTorch | Apache-2.0 |
| `pp_ocr` | Recognition | PP-OCRv6 tiny, small, medium | 50 languages with Japanese, Chinese and English; no Japanese in tiny | PyTorch | Apache-2.0 |
| `ndl` | Recognition | [NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite) for lines of up to 30, 50 or 100 characters | Japanese, vertical and horizontal | ONNX Runtime | CC BY 4.0, National Diet Library, Japan |

The presets `japanese_*` read horizontal lines with PP-OCRv6 and vertical ones with the NDL model, since PP-OCRv6 loses punctuation and long vowel marks in vertical Japanese.

An image is ordered as one block of text: the columns of a newspaper page are not told apart. Lines that run upside down are not recognized.

## Installation

Python 3.12 or newer.

```bash
uv pip install -e . --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

```python
from PIL import Image

from ocr import READER_PRESETS, ReadingStyle, ReadingVisualizer, TextReaderLoader

reader = TextReaderLoader.load(READER_PRESETS.load("reader/japanese_small"))
image = Image.open("sign.jpg").convert("RGB")
result = reader.read(image)

print(result.text)
for line in result:
    print(line.text, line.confidence, line.is_vertical, line.corners)

# Japanese labels need a font with Japanese characters.
ReadingVisualizer(style=ReadingStyle(font_path="NotoSansJP-Regular.ttf")).draw(image, result).save("read.png")
```

Finding text without reading it needs the detector only:

```python
from ocr import READER_PRESETS, TextDetectorLoader

regions = TextDetectorLoader.load(READER_PRESETS.load("reader/japanese_small").detector).detect(image)
```

The [presets](src/ocr/config/README.md) are YAML files that Hydra configs can build on. Weights are downloaded on first use at pinned versions and verified.
