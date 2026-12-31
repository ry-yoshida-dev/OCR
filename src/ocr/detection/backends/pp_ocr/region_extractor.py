from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from array_type import Float32Array, UInt8Array
from image_tools import ImageSize

from ....results import TextRegions
from .parameters import PpOcrDetectorParameters


@dataclass(frozen=True, kw_only=True)
class RegionExtractor:
    """
    Turns the map of text scores of the model into regions, as differentiable binarization does.

    Attributes
    ----------
    parameters : PpOcrDetectorParameters
        Thresholds and expansion.
    """

    parameters: PpOcrDetectorParameters

    def extract(self, scores: Float32Array, image_size: ImageSize) -> TextRegions:
        """
        Find the regions of one image.

        Parameters
        ----------
        scores : Float32Array
            Score of every pixel of the model input, shape (H, W).
        image_size : ImageSize
            Size of the image, in whose pixels the regions are given.

        Returns
        -------
        TextRegions
            The regions, by descending confidence.
        """
        marked: UInt8Array = (scores > self.parameters.pixel_threshold).astype(np.uint8)
        contours: Sequence[np.ndarray] = cv2.findContours(marked, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        corners: list[Float32Array] = []
        confidences: list[float] = []
        for contour in contours[: self.parameters.maximum_regions]:
            center, (width, height), angle = cv2.minAreaRect(contour)
            if min(width, height) < self.parameters.minimum_side:
                continue
            confidence: float = self._mean_score(scores, cv2.boxPoints((center, (width, height), angle)))
            if confidence < self.parameters.region_threshold:
                continue
            # Moving every side outwards by the offset of the reference gives its expanded polygon for a rectangle.
            growth: float = width * height * self.parameters.expansion_ratio / (width + height)
            corners.append(self._clockwise(cv2.boxPoints((center, (width + growth, height + growth), angle))))
            confidences.append(confidence)
        order: np.ndarray = np.argsort(-np.array(confidences, dtype=np.float32), kind="stable")
        scale: Float32Array = np.array(
            [image_size.width / scores.shape[1], image_size.height / scores.shape[0]], dtype=np.float32
        )
        limits: Float32Array = np.array([image_size.width, image_size.height], dtype=np.float32)
        stacked: Float32Array = np.array(corners, dtype=np.float32).reshape(-1, 4, 2)[order]
        return TextRegions(
            corners=np.clip(stacked * scale, 0.0, limits).astype(np.float32),
            confidences=np.array(confidences, dtype=np.float32)[order],
            image_size=image_size,
        )

    @staticmethod
    def _mean_score(scores: Float32Array, corners: np.ndarray) -> float:
        height, width = scores.shape
        limits: np.ndarray = np.array([width - 1, height - 1])
        first: np.ndarray = np.clip(np.floor(corners.min(axis=0)), 0, limits).astype(np.int32)
        last: np.ndarray = np.clip(np.ceil(corners.max(axis=0)), 0, limits).astype(np.int32)
        mask: UInt8Array = np.zeros((last[1] - first[1] + 1, last[0] - first[0] + 1), dtype=np.uint8)
        cv2.fillPoly(mask, [(corners - first).astype(np.int32)], (1,))
        return float(cv2.mean(scores[first[1] : last[1] + 1, first[0] : last[0] + 1], mask)[0])

    @staticmethod
    def _clockwise(corners: np.ndarray) -> Float32Array:
        """Order corners from the top left one: the upper and lower of the two leftmost, and of the two rightmost."""
        by_x: np.ndarray = corners[np.argsort(corners[:, 0], kind="stable")]
        left: np.ndarray = by_x[:2][np.argsort(by_x[:2, 1], kind="stable")]
        right: np.ndarray = by_x[2:][np.argsort(by_x[2:, 1], kind="stable")]
        return np.stack([left[0], right[0], right[1], left[1]]).astype(np.float32)
