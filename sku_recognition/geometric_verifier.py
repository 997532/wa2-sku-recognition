from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image


class SIFTVerifier:
    """Conservative packaging-texture verification for ambiguous DINO matches."""

    def __init__(
        self,
        nfeatures: int = 1000,
        ratio_threshold: float = 0.72,
        min_good_matches: int = 15,
        min_inliers: int = 12,
        min_inlier_ratio: float = 0.45,
        min_inlier_gap: int = 5,
    ) -> None:
        import cv2

        self.cv2 = cv2
        self.detector = cv2.SIFT_create(
            nfeatures=nfeatures,
            contrastThreshold=0.02,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio_threshold = ratio_threshold
        self.min_good_matches = min_good_matches
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.min_inlier_gap = min_inlier_gap
        self._reference_cache: dict[str, tuple[list[Any], np.ndarray | None]] = {}

    def verify(
        self,
        crop: Image.Image,
        candidates: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        query_gray = self.cv2.cvtColor(np.asarray(crop.convert("RGB")), self.cv2.COLOR_RGB2GRAY)
        query_keypoints, query_descriptors = self.detector.detectAndCompute(query_gray, None)
        if query_descriptors is None or len(query_keypoints) < 8:
            return {
                "verified": False,
                "reason": "query_has_too_few_local_features",
                "query_keypoints": len(query_keypoints),
                "candidates": [],
            }

        rows: list[dict[str, Any]] = []
        for candidate in candidates:
            reference_path = Path(candidate["reference_path"]).expanduser().resolve()
            reference_keypoints, reference_descriptors = self._reference_features(reference_path)
            good_matches = []
            inliers = 0
            if reference_descriptors is not None and len(reference_descriptors) >= 2:
                pairs = self.matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
                good_matches = [
                    first
                    for pair in pairs
                    if len(pair) == 2
                    for first, second in [pair]
                    if first.distance < self.ratio_threshold * second.distance
                ]
                if len(good_matches) >= 4:
                    source = np.float32(
                        [query_keypoints[match.queryIdx].pt for match in good_matches]
                    ).reshape(-1, 1, 2)
                    destination = np.float32(
                        [reference_keypoints[match.trainIdx].pt for match in good_matches]
                    ).reshape(-1, 1, 2)
                    try:
                        _, mask = self.cv2.findHomography(
                            source,
                            destination,
                            self.cv2.RANSAC,
                            5.0,
                        )
                    except self.cv2.error:
                        mask = None
                    if mask is not None:
                        inliers = int(mask.sum())
            ratio = inliers / max(1, len(good_matches))
            rows.append(
                {
                    "sku_id": candidate["sku_id"],
                    "reference": candidate["reference_display"],
                    "good_matches": len(good_matches),
                    "ransac_inliers": inliers,
                    "inlier_ratio": round(ratio, 6),
                }
            )

        rows.sort(
            key=lambda row: (
                row["ransac_inliers"],
                row["inlier_ratio"],
                row["good_matches"],
            ),
            reverse=True,
        )
        if not rows:
            return {
                "verified": False,
                "reason": "no_geometric_candidates",
                "query_keypoints": len(query_keypoints),
                "candidates": [],
            }
        best = rows[0]
        second_inliers = rows[1]["ransac_inliers"] if len(rows) > 1 else 0
        verified = bool(
            best["good_matches"] >= self.min_good_matches
            and best["ransac_inliers"] >= self.min_inliers
            and best["inlier_ratio"] >= self.min_inlier_ratio
            and best["ransac_inliers"] - second_inliers >= self.min_inlier_gap
        )
        return {
            "verified": verified,
            "reason": "strong_unique_geometry" if verified else "insufficient_unique_geometry",
            "chosen_sku_id": best["sku_id"] if verified else None,
            "query_keypoints": len(query_keypoints),
            "candidates": rows,
        }

    def _reference_features(self, path: Path) -> tuple[list[Any], np.ndarray | None]:
        key = str(path)
        cached = self._reference_cache.get(key)
        if cached is not None:
            return cached
        image = self.cv2.imread(str(path), self.cv2.IMREAD_GRAYSCALE)
        if image is None:
            result: tuple[list[Any], np.ndarray | None] = ([], None)
        else:
            result = self.detector.detectAndCompute(image, None)
        self._reference_cache[key] = result
        return result
