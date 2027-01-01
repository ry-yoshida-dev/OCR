import json
from pathlib import Path

import numpy as np
import onnx
import torch
from array_type import Float32Array
from transformers import (
    PPLCNetV4Config,
    PPOCRV6SmallDetConfig,
    PPOCRV6SmallDetForObjectDetection,
    PPOCRV6SmallRecConfig,
    PPOCRV6SmallRecForTextRecognition,
    PPOCRV6TinyRecConfig,
    PPOCRV6TinyRecForTextRecognition,
    PreTrainedModel,
)

from ocr.backends.recognition.pp_ocr.architecture import PpOcrRecognizerArchitecture


def _backbone(downsampling: int | list[int]) -> PPLCNetV4Config:
    """One narrow block per stage instead of the published ones."""
    is_detector: bool = isinstance(downsampling, int)
    configuration: PPLCNetV4Config = PPLCNetV4Config.from_dict(
        {
            "stem_channels": [3, 8, 16],
            "stem_type": "large" if is_detector else "small",
            "out_features": ["stage1", "stage2", "stage3", "stage4"],
            "out_indices": [1, 2, 3, 4],
            "block_configs": [
                [[3, 16, 16, 1, True]],
                [[3, 16, 16, 2 if is_detector else 1, False]],
                [[3, 16, 16, downsampling, False]],
                [[3, 16, 16, downsampling, False]],
            ],
        }
    )
    return configuration


def save_detector(directory: Path) -> PPOCRV6SmallDetForObjectDetection:
    """Save a detector of random weights as ``transformers`` does, and return it."""
    torch.manual_seed(0)
    model: PPOCRV6SmallDetForObjectDetection = PPOCRV6SmallDetForObjectDetection(
        PPOCRV6SmallDetConfig(backbone_config=_backbone(2), layer_list_out_channels=[16] * 4, neck_out_channels=16)
    )
    model.train(False).save_pretrained(directory)
    return model


def save_recognizer(
    directory: Path,
    characters: list[str],
    architecture: PpOcrRecognizerArchitecture = PpOcrRecognizerArchitecture.TINY,
) -> PreTrainedModel:
    """Save a recognizer of random weights with its characters, and return it."""
    torch.manual_seed(0)
    backbone: PPLCNetV4Config = _backbone([2, 1])
    class_count: int = max(len(characters), 1)
    model: PreTrainedModel
    match architecture:
        case PpOcrRecognizerArchitecture.TINY:
            model = PPOCRV6TinyRecForTextRecognition(
                PPOCRV6TinyRecConfig(backbone_config=backbone, hidden_size=16, head_out_channels=class_count)
            )
        case PpOcrRecognizerArchitecture.SMALL:
            model = PPOCRV6SmallRecForTextRecognition(
                PPOCRV6SmallRecConfig(backbone_config=backbone, hidden_size=16, head_out_channels=class_count)
            )
    model.train(False).save_pretrained(directory)
    (directory / "preprocessor_config.json").write_text(
        json.dumps({"image_processor_type": "PPOCRV6SmallRecImageProcessor", "character_list": characters}),
        encoding="utf-8",
    )
    return model


def save_ndl_recognizer(
    path: Path, scores: Float32Array, characters: str, input_shape: tuple[int | str, ...] = (1, 3, 24, 256)
) -> None:
    """Save an ONNX model giving ``scores`` for every image, with ``NDLmoji.yaml`` next to it."""
    nodes: list[onnx.NodeProto] = [
        onnx.helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
        onnx.helper.make_node("Mul", ["mean", "zero"], ["nothing"]),
        onnx.helper.make_node("Add", ["scores", "nothing"], ["output"]),
    ]
    graph: onnx.GraphProto = onnx.helper.make_graph(
        nodes,
        "ndl",
        [onnx.helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, input_shape)],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, scores.shape)],
        [
            onnx.numpy_helper.from_array(scores, "scores"),
            onnx.numpy_helper.from_array(np.zeros((), dtype=np.float32), "zero"),
        ],
    )
    onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8), path)
    path.with_name("NDLmoji.yaml").write_text(
        json.dumps({"model": {"charset_test": characters}}, ensure_ascii=False), encoding="utf-8"
    )
