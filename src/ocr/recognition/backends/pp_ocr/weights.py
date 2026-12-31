"""
Recognition checkpoints of PP-OCRv6 in the format of ``transformers``, published by PaddlePaddle.

Every model card declares ``license: apache-2.0``. The training data is Baidu's own and not published. Pinned to the
commits read in December 2026; the digest of ``model.safetensors`` is the Hub's LFS object id, the others the sha256 of
the downloaded files.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="PaddlePaddle",
    origin=WorkOrigin(
        authors="PaddlePaddle, Baidu",
        project_url="https://github.com/PaddlePaddle/PaddleOCR",
        paper_url="https://arxiv.org/abs/2606.13108",
    ),
    weights_license=License.APACHE_2_0,
)

PP_OCR_RECOGNITION_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "PP-OCRv6_tiny_rec_safetensors",
        "6f2d2d51b4b4226d7a2329a02f416f4994106f3a",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7",
                size_bytes=4474264,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="d8a130cc18e1833aa5f352e057b5cd0e254c46efc5709823f73d53a8b5a42969",
                size_bytes=788,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="196f42619e2e9e0e93a6dc1a622fa1c664628e1c63ce116b376275b3e192125f",
                size_bytes=75758,
            ),
        ),
    ),
    _WEIGHTS_FACTORY.weights(
        "PP-OCRv6_small_rec_safetensors",
        "fe049fb103f57443fe8840c54ed06b702f3c1de5",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="f65a332afe5aa663f0b9d5706f4ae8457b5b4058a842d5c1eb22df505c27d642",
                size_bytes=21204736,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="8693fd8485e8543e13d0f6dde3891a3f4af9a47fc4e3a391fbed71f8015c899e",
                size_bytes=1083,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="2b24fa36f548893f26a931cf44f1a1a6b2b14ed7e2f8f8e28e6848801a8278db",
                size_bytes=206177,
            ),
        ),
    ),
    _WEIGHTS_FACTORY.weights(
        "PP-OCRv6_medium_rec_safetensors",
        "024cad6a831de75c2c3c26e711ba8c4a82ccd24b",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="5f43c16f2a684b1d2284662178bdb604febd3d6bfdb5ca73828d08d0f7c0c3e9",
                size_bytes=76741720,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="aa5f351b4a7df95cc4953f013d53a6d44205f1bb0aee0ec7eb243d1d8fae1c27",
                size_bytes=1131,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="2b24fa36f548893f26a931cf44f1a1a6b2b14ed7e2f8f8e28e6848801a8278db",
                size_bytes=206177,
            ),
        ),
    ),
)
"""The tiny, small and medium model, pinned with their configuration files."""
