import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate import (
    character_error_rate,
    corner_error,
    evaluate_dataset,
    evaluate_split,
    field_accuracy,
    intersection_over_union,
    word_error_rate,
)


class EvaluationMetricTests(unittest.TestCase):
    def test_identical_polygon_has_iou_one(self):
        polygon = np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]])
        self.assertAlmostEqual(intersection_over_union(polygon, polygon), 1.0)

    def test_non_overlapping_polygons_have_iou_zero(self):
        first = np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]])
        second = np.asarray([[20, 20], [30, 20], [30, 30], [20, 30]])
        self.assertEqual(intersection_over_union(first, second), 0.0)

    def test_corner_error_uses_mean_distance(self):
        target = np.asarray([[0, 0], [10, 0], [10, 10], [0, 10]])
        predicted = target + np.asarray([3, 4])
        self.assertAlmostEqual(corner_error(predicted, target), 5.0)

    def test_text_and_field_metrics(self):
        self.assertAlmostEqual(character_error_rate("CARD", "CARS"), 0.25)
        self.assertAlmostEqual(word_error_rate("A CARD", "A CAR"), 0.5)
        self.assertAlmostEqual(
            field_accuracy({"date_of_birth": "01/02/2000"}, {}),
            0.0,
        )

    def test_dataset_metrics_aggregate_geometry_and_fields(self):
        corners = [[0, 0], [10, 0], [10, 10], [0, 10]]
        metrics = evaluate_dataset(
            [{"corners": corners, "fields": {"date_of_birth": "01/02/2000"}}],
            [{"corners": corners, "fields": {"date_of_birth": "01/02/2000"}}],
        )

        self.assertEqual(metrics["mean_iou"], 1.0)
        self.assertEqual(metrics["mean_corner_error_px"], 0.0)
        self.assertEqual(metrics["field_accuracy"], 1.0)

    def test_split_evaluation_writes_no_field_values_to_rows(self):
        corners = [[0, 0], [20, 0], [20, 10], [0, 10]]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "val").mkdir()
            (root / "annotations").mkdir()
            (root / "val" / "card.jpg").touch()
            (root / "annotations" / "card.json").write_text(
                json.dumps({
                    "corners": corners,
                    "fields": {"date_of_birth": "01/02/2000"},
                }),
                encoding="utf-8",
            )
            with patch(
                "evaluate.process_image",
                return_value={
                    "success": True,
                    "corners": corners,
                    "ocr": {"fields": {"date_of_birth": "01/02/2000"}},
                },
            ):
                summary, rows = evaluate_split("val", root, 0.9)

        self.assertEqual(summary["n_images"], 1)
        self.assertEqual(summary["per_field"]["date_of_birth"]["accuracy"], 1.0)
        self.assertTrue(rows[0]["end_to_end"])
        self.assertNotIn("01/02/2000", str(rows[0]))


if __name__ == "__main__":
    unittest.main()
