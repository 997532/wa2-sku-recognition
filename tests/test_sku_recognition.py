from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from PIL import Image

from sku_recognition.catalog import Catalog, CatalogError
from sku_recognition.annotate import save_annotated_image
from sku_recognition.cli import build_parser
from sku_recognition.encoder import model_fingerprint
from sku_recognition.evaluation import recommend_thresholds
from sku_recognition.index_store import LoadedIndex, build_index, load_index
from sku_recognition.preprocess import preprocess_path
from sku_recognition.proposals import (
    Box,
    box_containment,
    box_iou,
    generate_proposals,
    non_max_suppression,
    suppress_overlapping_detections,
)
from sku_recognition.recognizer import recognize
from sku_recognition.sam3_bridge import _boxes_from_worker_result
from sku_recognition.scene_recognizer import detect_scene


class FakeEncoder:
    def __init__(self, model_source: Path, dimension: int = 3):
        self.model_source = str(model_source)
        self.dimension = dimension
        self.device = "fake-cpu"
        self.calls = 0
        self.fixed: np.ndarray | None = None

    def encode_arrays(self, arrays, batch_size=16):
        self.calls += len(arrays)
        if self.fixed is not None:
            return np.repeat(self.fixed[None, :], len(arrays), axis=0).astype(np.float32)
        values = []
        for array in arrays:
            vector = np.asarray([float(array.mean()), float(array.std()), 1.0], dtype=np.float32)
            vector /= np.linalg.norm(vector)
            values.append(vector)
        return np.stack(values)


class ColorEncoder(FakeEncoder):
    def encode_arrays(self, arrays, batch_size=16):
        self.calls += len(arrays)
        values = []
        for array in arrays:
            channel = int(np.argmax(array.mean(axis=(1, 2))))
            vector = np.zeros(self.dimension, dtype=np.float32)
            vector[channel] = 1.0
            values.append(vector)
        return np.stack(values)


class SKURecognitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"hidden_size": 3}', encoding="utf-8")
        (self.model / "model.safetensors").write_bytes(b"test-weights")

    def tearDown(self):
        self.temp.cleanup()

    def make_catalog(self, thresholds=True) -> Catalog:
        skus = {}
        for number, name in ((1, "商品甲"), (2, "商品乙")):
            sku_id = f"SKU_{number:03d}"
            skus[sku_id] = {
                "name": name,
                "aliases": [],
                "reference_images_dir": f"reference_images/{sku_id}",
                "dinov2_feature_file": f"dinov2_features/{sku_id}.npy",
                "dinov2_similarity_threshold": 0.9 if thresholds else None,
                "dinov2_top1_top2_margin": 0.1 if thresholds else None,
                "default_slots": [f"S{number}"],
            }
        path = self.root / "sku_catalog.yaml"
        path.write_text(yaml.safe_dump({"metadata": {}, "skus": skus}, allow_unicode=True), encoding="utf-8")
        return Catalog.load(path)

    def add_image(self, catalog: Catalog, sku_id: str, name: str, color: tuple[int, int, int]) -> Path:
        directory = catalog.skus[sku_id].reference_images_dir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        Image.new("RGB", (32, 48), color).save(path)
        return path

    def test_catalog_and_audit(self):
        catalog = self.make_catalog()
        self.add_image(catalog, "SKU_001", "front.jpg", (255, 0, 0))
        report = catalog.audit()
        self.assertEqual(report["sku_count"], 2)
        self.assertEqual(report["image_count"], 1)
        self.assertEqual(report["skus_without_images"], ["SKU_002"])

    def test_duplicate_catalog_name_is_rejected(self):
        path = self.root / "bad.yaml"
        path.write_text(
            yaml.safe_dump({"skus": {"A": {"name": "同名"}, "B": {"name": "同名"}}}, allow_unicode=True),
            encoding="utf-8",
        )
        with self.assertRaises(CatalogError):
            Catalog.load(path)

    def test_catalog_resolves_product_name_and_sku_variants(self):
        catalog = self.make_catalog()
        self.assertEqual(catalog.resolve_sku("商品甲").sku_id, "SKU_001")
        self.assertEqual(catalog.resolve_sku(" SKU-2 ").sku_id, "SKU_002")
        self.assertEqual(catalog.resolve_sku("2").sku_id, "SKU_002")
        with self.assertRaises(CatalogError):
            catalog.resolve_sku("不存在的商品")

    def test_locate_cli_requires_image_name_and_output(self):
        args = build_parser().parse_args(
            [
                "locate",
                "--image",
                "scene.jpg",
                "--name",
                "商品甲",
                "--output",
                "marked.jpg",
            ]
        )
        self.assertEqual(args.command, "locate")
        self.assertEqual(args.product_name, "商品甲")
        self.assertEqual(args.proposal_mode, "auto")

    def test_preprocess_and_invalid_crop(self):
        image = self.root / "tall.jpg"
        Image.new("RGB", (40, 120), (20, 30, 40)).save(image)
        array = preprocess_path(image, mode="square-pad")
        self.assertEqual(array.shape, (3, 224, 224))
        self.assertEqual(array.dtype, np.float32)
        with self.assertRaises(ValueError):
            preprocess_path(image, crop=(0, 0, 999, 999))

    def test_incremental_index_reuses_unchanged_hashes(self):
        catalog = self.make_catalog()
        self.add_image(catalog, "SKU_001", "front.jpg", (255, 0, 0))
        self.add_image(catalog, "SKU_002", "front.jpg", (0, 255, 0))
        encoder = FakeEncoder(self.model)
        first = build_index(catalog, encoder, "index", batch_size=2)
        self.assertEqual(first["encoded_unique_images"], 2)
        self.assertEqual(first["indexed_skus"], 2)
        second_encoder = FakeEncoder(self.model)
        second = build_index(catalog, second_encoder, "index", batch_size=2)
        self.assertEqual(second["encoded_unique_images"], 0)
        self.assertEqual(second["reused_unique_images"], 2)
        loaded = load_index(self.root / "index")
        self.assertEqual(loaded.embeddings.shape, (2, 3))
        self.assertTrue(catalog.skus["SKU_001"].feature_file.is_file())

    def test_match_unknown_ambiguous_and_uncalibrated(self):
        catalog = self.make_catalog()
        query = self.root / "query.jpg"
        Image.new("RGB", (32, 32), (255, 255, 255)).save(query)
        embeddings = np.asarray([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
        records = [
            {"sku_id": "SKU_001", "name": "商品甲", "path": "a.jpg", "sha256": "a"},
            {"sku_id": "SKU_002", "name": "商品乙", "path": "b.jpg", "sha256": "b"},
        ]
        meta = {
            "schema_version": 1,
            "model_fingerprint": model_fingerprint(self.model),
            "preprocess_mode": "square-pad",
            "preprocess_version": "test",
        }
        index = LoadedIndex(self.root, embeddings, records, meta)
        encoder = FakeEncoder(self.model, dimension=2)
        encoder.fixed = np.asarray([1.0, 0.0], dtype=np.float32)
        self.assertEqual(recognize(query, catalog, index, encoder)["status"], "MATCH")
        self.assertEqual(recognize(query, catalog, index, encoder, similarity_threshold=1.01)["status"], "UNKNOWN")
        self.assertEqual(recognize(query, catalog, index, encoder, margin_threshold=0.3)["status"], "AMBIGUOUS")
        uncalibrated = self.make_catalog(thresholds=False)
        result = recognize(query, uncalibrated, index, encoder)
        self.assertEqual(result["status"], "UNCALIBRATED")
        self.assertEqual(result["best"]["name"], "商品甲")

    def test_threshold_recommendation(self):
        rows = [
            {"top1_score": 0.95, "top1_top2_margin": 0.20, "correct": True},
            {"top1_score": 0.90, "top1_top2_margin": 0.15, "correct": True},
            {"top1_score": 0.70, "top1_top2_margin": 0.01, "correct": False},
        ]
        result = recommend_thresholds(rows, target_precision=1.0)
        self.assertEqual(result["precision"], 1.0)
        self.assertGreaterEqual(result["correct_accepted"], 1)

    def test_box_overlap_and_instance_aware_nms(self):
        first = Box(0, 0, 100, 100)
        nested = Box(10, 10, 90, 90)
        separate = Box(120, 0, 220, 100)
        self.assertGreater(box_iou(first, nested), 0.6)
        self.assertEqual(box_containment(first, nested), 1.0)
        items = [
            {"_box": first, "_rank_score": 0.9, "sku_id": "SKU_001"},
            {"_box": nested, "_rank_score": 0.8, "sku_id": "SKU_001"},
            {"_box": separate, "_rank_score": 0.7, "sku_id": "SKU_001"},
        ]
        kept = non_max_suppression(items)
        self.assertEqual(len(kept), 2)
        self.assertIn(separate, [item["_box"] for item in kept])
        contained_different_skus = [
            {"_box": first, "_rank_score": 0.9, "sku_id": "SKU_001"},
            {"_box": nested, "_rank_score": 0.8, "sku_id": "SKU_002"},
        ]
        self.assertEqual(len(non_max_suppression(contained_different_skus)), 2)
        distinct_sam_instances = [
            {
                "_box": Box(0, 0, 200, 200, "sam3_text", 0.9, "product", instance_id=1),
                "_rank_score": 0.9,
                "sku_id": "SKU_001",
            },
            {
                "_box": Box(60, 60, 140, 140, "sam3_text", 0.8, "product", instance_id=2),
                "_rank_score": 0.8,
                "sku_id": "SKU_001",
            },
        ]
        self.assertEqual(len(non_max_suppression(distinct_sam_instances)), 2)
        overlapping_instances = [
            {"_box": Box(0, 0, 100, 100), "_rank_score": 0.9},
            {"_box": Box(40, 0, 140, 100), "_rank_score": 0.8},
        ]
        self.assertEqual(len(non_max_suppression(overlapping_instances)), 2)
        strict = suppress_overlapping_detections(overlapping_instances)
        self.assertEqual(len(strict), 1)
        self.assertIs(strict[0]["_box"], overlapping_instances[0]["_box"])
        touching_instances = [
            {"_box": Box(0, 0, 100, 100), "_rank_score": 0.9},
            {"_box": Box(100, 0, 200, 100), "_rank_score": 0.8},
        ]
        self.assertEqual(len(suppress_overlapping_detections(touching_instances)), 2)
        with self.assertRaises(ValueError):
            non_max_suppression(overlapping_instances, iou_threshold=0)

    def test_contour_proposals_find_plain_background_objects(self):
        image = Image.new("RGB", (400, 240), (245, 245, 240))
        pixels = np.asarray(image).copy()
        pixels[30:210, 40:130] = (220, 20, 20)
        pixels[50:200, 250:350] = (20, 210, 30)
        image = Image.fromarray(pixels)
        proposals = generate_proposals(image, mode="contours", max_proposals=40)
        foreground = [box for box in proposals if box.source == "foreground"]
        self.assertIn([40, 30, 130, 210], [box.as_list() for box in foreground])
        self.assertIn([250, 50, 350, 200], [box.as_list() for box in foreground])

    def test_manual_multi_sku_detection_and_annotation(self):
        catalog = self.make_catalog(thresholds=False)
        image_path = self.root / "scene.png"
        pixels = np.full((180, 420, 3), 245, dtype=np.uint8)
        pixels[20:160, 20:190] = (255, 0, 0)
        pixels[20:160, 230:400] = (0, 255, 0)
        Image.fromarray(pixels).save(image_path)
        embeddings = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        records = [
            {"sku_id": "SKU_001", "name": "商品甲", "path": "a.jpg", "sha256": "a"},
            {"sku_id": "SKU_002", "name": "商品乙", "path": "b.jpg", "sha256": "b"},
        ]
        index = LoadedIndex(
            self.root,
            embeddings,
            records,
            {
                "schema_version": 1,
                "model_fingerprint": model_fingerprint(self.model),
                "preprocess_mode": "square-pad",
                "preprocess_version": "test",
            },
        )
        encoder = ColorEncoder(self.model, dimension=3)
        report, image = detect_scene(
            image_path,
            catalog,
            index,
            encoder,
            proposal_mode="manual",
            manual_boxes=[Box(20, 20, 190, 160, "manual", 1.0), Box(230, 20, 400, 160, "manual", 1.0)],
            similarity_threshold=0.9,
            margin_threshold=0.2,
            threshold_source="test",
        )
        self.assertEqual(report["detection_count"], 2)
        self.assertEqual(report["overlap_policy"], "strict_no_intersection")
        self.assertEqual(report["overlap_suppressed_count"], 0)
        self.assertEqual({item["sku_id"] for item in report["detections"]}, {"SKU_001", "SKU_002"})
        output = save_annotated_image(image, report, self.root / "annotated.jpg")
        self.assertTrue(output.is_file())

    def test_sam3_worker_boxes_are_filtered_deduplicated_and_keep_prompt(self):
        result = {
            "proposals": [
                {
                    "bbox": [10, 10, 60, 90],
                    "score": 0.91,
                    "prompt": "product",
                    "mask_area_ratio": 0.18,
                },
                {
                    "bbox": [11, 11, 61, 91],
                    "score": 0.80,
                    "prompt": "box",
                    "mask_area_ratio": 0.17,
                },
                {"bbox": [0, 0, 200, 100], "score": 0.99, "prompt": "product"},
                {"bbox": ["bad", 0, 5, 5], "score": 0.50},
            ]
        }
        boxes, filtered = _boxes_from_worker_result(
            result,
            (200, 100),
            max_proposals=20,
            min_area_ratio=0.01,
            max_area_ratio=0.90,
            padding_ratio=0.0,
        )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].prompt, "product")
        self.assertEqual(boxes[0].as_list(), [10, 10, 60, 90])
        self.assertEqual(filtered["duplicate"], 1)
        self.assertEqual(filtered["area_out_of_range"], 1)
        self.assertEqual(filtered["invalid_box"], 1)

    def test_scene_with_explicit_empty_proposals_is_not_an_error(self):
        catalog = self.make_catalog(thresholds=False)
        image_path = self.root / "empty.png"
        Image.new("RGB", (100, 100), (240, 240, 240)).save(image_path)
        index = LoadedIndex(
            self.root,
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            [
                {"sku_id": "SKU_001", "name": "商品甲", "path": "a.jpg", "sha256": "a"},
                {"sku_id": "SKU_002", "name": "商品乙", "path": "b.jpg", "sha256": "b"},
            ],
            {
                "schema_version": 1,
                "model_fingerprint": model_fingerprint(self.model),
                "preprocess_mode": "square-pad",
                "preprocess_version": "test",
            },
        )
        encoder = FakeEncoder(self.model, dimension=2)
        report, _ = detect_scene(
            image_path,
            catalog,
            index,
            encoder,
            proposal_mode="manual",
            manual_boxes=[],
        )
        self.assertEqual(report["status"], "NO_PROPOSALS")
        self.assertEqual(report["detection_count"], 0)

    def test_identical_reference_images_are_forced_to_ambiguous(self):
        catalog = self.make_catalog(thresholds=False)
        image_path = self.root / "duplicate.png"
        Image.new("RGB", (100, 100), (255, 0, 0)).save(image_path)
        index = LoadedIndex(
            self.root,
            np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            [
                {"sku_id": "SKU_001", "name": "商品甲", "path": "a.jpg", "sha256": "same"},
                {"sku_id": "SKU_002", "name": "商品乙", "path": "b.jpg", "sha256": "same"},
            ],
            {
                "schema_version": 1,
                "model_fingerprint": model_fingerprint(self.model),
                "preprocess_mode": "square-pad",
                "preprocess_version": "test",
            },
        )
        encoder = FakeEncoder(self.model, dimension=2)
        encoder.fixed = np.asarray([1.0, 0.0], dtype=np.float32)
        report, _ = detect_scene(
            image_path,
            catalog,
            index,
            encoder,
            proposal_mode="manual",
            manual_boxes=[Box(0, 0, 100, 100, "manual", 1.0)],
            candidate_skus=["SKU_001"],
            similarity_threshold=0.5,
            margin_threshold=0.01,
            threshold_source="test",
        )
        self.assertEqual(report["detection_count"], 0)
        self.assertEqual(report["rejection_counts"]["indistinguishable_reference_data"], 1)

    def test_strong_geometry_can_resolve_an_ambiguous_dino_ranking(self):
        catalog = self.make_catalog(thresholds=False)
        image_path = self.root / "geometry.png"
        Image.new("RGB", (100, 100), (200, 50, 50)).save(image_path)
        embeddings = np.asarray([[1.0, 0.0], [0.995, 0.099875]], dtype=np.float32)
        index = LoadedIndex(
            self.root,
            embeddings,
            [
                {"sku_id": "SKU_001", "name": "商品甲", "path": "a.jpg", "sha256": "a"},
                {"sku_id": "SKU_002", "name": "商品乙", "path": "b.jpg", "sha256": "b"},
            ],
            {
                "schema_version": 1,
                "model_fingerprint": model_fingerprint(self.model),
                "preprocess_mode": "square-pad",
                "preprocess_version": "test",
            },
        )
        encoder = FakeEncoder(self.model, dimension=2)
        encoder.fixed = np.asarray([1.0, 0.0], dtype=np.float32)
        verifier_result = {
            "verified": True,
            "reason": "strong_unique_geometry",
            "chosen_sku_id": "SKU_002",
            "query_keypoints": 100,
            "candidates": [],
        }
        with patch("sku_recognition.scene_recognizer.SIFTVerifier") as verifier_class:
            verifier_class.return_value.verify.return_value = verifier_result
            report, _ = detect_scene(
                image_path,
                catalog,
                index,
                encoder,
                proposal_mode="manual",
                manual_boxes=[Box(0, 0, 100, 100, "manual", 1.0)],
                similarity_threshold=0.5,
                margin_threshold=0.02,
                threshold_source="test",
            )
        self.assertEqual(report["detection_count"], 1)
        self.assertEqual(report["detections"][0]["sku_id"], "SKU_002")
        self.assertEqual(report["detections"][0]["classification_method"], "dinov2+sift")
        self.assertEqual(report["geometric_verification"]["verified_final_detections"], 1)

    def test_candidate_scope_never_removes_global_top2_ambiguity(self):
        catalog = self.make_catalog(thresholds=False)
        image_path = self.root / "candidate.png"
        Image.new("RGB", (100, 100), (200, 50, 50)).save(image_path)
        index = LoadedIndex(
            self.root,
            np.asarray(
                [[1.0, 0.0], [0.999, float(np.sqrt(1 - 0.999**2))]],
                dtype=np.float32,
            ),
            [
                {"sku_id": "SKU_001", "name": "商品甲", "path": "a.jpg", "sha256": "a"},
                {"sku_id": "SKU_002", "name": "商品乙", "path": "b.jpg", "sha256": "b"},
            ],
            {
                "schema_version": 1,
                "model_fingerprint": model_fingerprint(self.model),
                "preprocess_mode": "square-pad",
                "preprocess_version": "test",
            },
        )
        encoder = FakeEncoder(self.model, dimension=2)
        encoder.fixed = np.asarray([1.0, 0.0], dtype=np.float32)
        report, _ = detect_scene(
            image_path,
            catalog,
            index,
            encoder,
            proposal_mode="manual",
            manual_boxes=[Box(0, 0, 100, 100, "manual", 1.0)],
            candidate_skus=["SKU_001"],
            similarity_threshold=0.5,
            margin_threshold=0.02,
            threshold_source="test",
            geometric_verification=False,
        )
        self.assertEqual(report["detection_count"], 0)
        self.assertEqual(report["rejection_counts"]["ambiguous_top1_top2"], 1)

    def test_shared_old_reference_does_not_block_new_unique_references(self):
        catalog = self.make_catalog(thresholds=False)
        image_path = self.root / "unique.png"
        Image.new("RGB", (100, 100), (200, 50, 50)).save(image_path)
        index = LoadedIndex(
            self.root,
            np.asarray(
                [
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.5, float(np.sqrt(0.75))],
                ],
                dtype=np.float32,
            ),
            [
                {"sku_id": "SKU_001", "name": "商品甲", "path": "shared-a.jpg", "sha256": "shared"},
                {"sku_id": "SKU_001", "name": "商品甲", "path": "unique-a.jpg", "sha256": "unique-a"},
                {"sku_id": "SKU_002", "name": "商品乙", "path": "shared-b.jpg", "sha256": "shared"},
                {"sku_id": "SKU_002", "name": "商品乙", "path": "unique-b.jpg", "sha256": "unique-b"},
            ],
            {
                "schema_version": 1,
                "model_fingerprint": model_fingerprint(self.model),
                "preprocess_mode": "square-pad",
                "preprocess_version": "test",
            },
        )
        encoder = FakeEncoder(self.model, dimension=2)
        encoder.fixed = np.asarray([1.0, 0.0], dtype=np.float32)
        report, _ = detect_scene(
            image_path,
            catalog,
            index,
            encoder,
            proposal_mode="manual",
            manual_boxes=[Box(0, 0, 100, 100, "manual", 1.0)],
            similarity_threshold=0.5,
            margin_threshold=0.02,
            threshold_source="test",
            geometric_verification=False,
        )
        self.assertEqual(report["detection_count"], 1)
        self.assertEqual(report["detections"][0]["sku_id"], "SKU_001")
        self.assertEqual(report["indistinguishable_reference_groups"], [])


if __name__ == "__main__":
    unittest.main()
