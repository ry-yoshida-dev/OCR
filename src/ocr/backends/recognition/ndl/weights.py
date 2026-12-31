"""
The text recognition models of NDLOCR-Lite, published by the National Diet Library, Japan.

Files: ``src/model`` and ``src/config`` of https://github.com/ndl-lab/ndlocr-lite, pinned to a commit of December 2026.
License: CC BY 4.0 (``LICENCE``). The README asks to follow the DINOv3 License too when using the layout model, which is
built on DINOv3; that model is not used here. The recognizers are PARSeq models trained by the library.
"""

from file_downloader import RemoteFile, UrlSource
from license_kit import License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

_DIRECTORY: str = "https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/339d8e458774f8f63b833135df16ccae500eb04a/src"
_CHARACTERS: RemoteFile = RemoteFile(
    filename="NDLmoji.yaml",
    sources=(UrlSource(url=f"{_DIRECTORY}/config/NDLmoji.yaml"),),
    sha256="f6ad5a2de444b495155866af811cf1a98309dcae3225db802767ea531a2dc529",
    size_bytes=42434,
)


def _weights(name: str, filename: str, sha256: str, size_bytes: int) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=filename,
                sources=(UrlSource(url=f"{_DIRECTORY}/model/{filename}"),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
            _CHARACTERS,
        ),
        weight_format=WeightFormat.ONNX,
        weights_license=License.CC_BY_4_0,
        origin=WorkOrigin(authors="National Diet Library, Japan", project_url="https://github.com/ndl-lab/ndlocr-lite"),
    )


NDL_WEIGHTS: tuple[ModelWeights, ...] = (
    _weights(
        "ndl-parseq-30",
        "parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
        sha256="063ec5b3201bce79d56c3ad73b5726cf76ec6a82f42e11a89466ae683755296c",
        size_bytes=36738502,
    ),
    _weights(
        "ndl-parseq-50",
        "parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
        sha256="d3dd9e7733aeff5c9f50687c7da6e8d01915a0bf07cfbefe1d9ac58241c61471",
        size_bytes=37808553,
    ),
    _weights(
        "ndl-parseq-100",
        "parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
        sha256="06462b0dbd5b0b8508545c8c3d485cf20dbf4ffa652fe145e69c9e7457080602",
        size_bytes=42588187,
    ),
)
"""One model per longest line, of 30, 50 and 100 characters; longer lines are cut off."""
