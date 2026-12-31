# config

## Overview

YAML presets of `TextReaderSettings`, loaded with `READER_PRESETS.load("reader/japanese_small")` or with `config@_global_: reader/japanese_small` in the defaults list of a Hydra config whose `hydra.searchpath` holds `pkg://ocr`. Every field is written out, so an override of any needs no `+`.

## Components

| Component | Horizontal lines | Vertical lines |
| --------- | ---------------- | -------------- |
| [reader/japanese_small.yaml](./reader/japanese_small.yaml), [reader/japanese_medium.yaml](./reader/japanese_medium.yaml) | PP-OCRv6 | NDL |
| [reader/japanese_print.yaml](./reader/japanese_print.yaml) | NDL | NDL |
| [reader/multilingual_tiny.yaml](./reader/multilingual_tiny.yaml), [reader/multilingual_small.yaml](./reader/multilingual_small.yaml), [reader/multilingual_medium.yaml](./reader/multilingual_medium.yaml) | PP-OCRv6 | PP-OCRv6 |

`tiny`, `small` and `medium` are the sizes of the PP-OCRv6 models; `tiny` reads no Japanese. Long and narrow images need much memory with `medium`; lower `detector.parameters.maximum_side` for them.
