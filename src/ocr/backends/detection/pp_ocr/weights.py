"""
Detection checkpoints of PP-OCRv6 in the format of ``transformers``, published by PaddlePaddle.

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

PP_OCR_DETECTION_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "PP-OCRv6_tiny_det_safetensors",
        "07595f982703daf0d4e120a12a01da8073542f3a",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="cae3c88d2a9902fd0293e6b17990428f54bfa7ec98f800a4368e95423a754d16",
                size_bytes=1786412,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="911288a948ee0aa617bd70cdd299315b990db08c611aebea8afb087d041d7d36",
                size_bytes=1085,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="74421569a28a78d417db320f9bc039ce0997a1defe2b35f259dfc74299c9f1ed",
                size_bytes=838,
            ),
        ),
    ),
    _WEIGHTS_FACTORY.weights(
        "PP-OCRv6_small_det_safetensors",
        "eae2ee920a39fb3087637d3dbb58df1896ec1f24",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="89a96a8adc4e9cd0c994098edc76022e496d35844392562b4694c8fbc583f2da",
                size_bytes=9938124,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="b42d76ab6325d5234e1afc9987b73dc592b0ec8437c8a29d46ba6209b79252eb",
                size_bytes=1096,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="74421569a28a78d417db320f9bc039ce0997a1defe2b35f259dfc74299c9f1ed",
                size_bytes=838,
            ),
        ),
    ),
    _WEIGHTS_FACTORY.weights(
        "PP-OCRv6_medium_det_safetensors",
        "4236c2b61741a259c091fd879dcc4edc339e916c",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="bd393266c02e1a680b1b34c301d5d0d81e6290440b7f8ab0f5d5032276b17eb1",
                size_bytes=88020412,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="3ea7e760f64255c152ba139e2f5f798303f7189b87c923cf498e2b2e830cadd3",
                size_bytes=2134,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="74421569a28a78d417db320f9bc039ce0997a1defe2b35f259dfc74299c9f1ed",
                size_bytes=838,
            ),
        ),
    ),
)
"""The tiny, small and medium model, pinned with their configuration files."""
