"""Evaluate card detection and field extraction against JSON annotations.

Run with:
    python evaluate.py --split val
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from src.pipeline import process_image
from src.rectify import order_corners

log = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DATE_FIELDS = {"date_of_birth", "date_of_issue", "expiry_date"}


def intersection_over_union(
    predicted: np.ndarray,
    target: np.ndarray,
) -> float:
    """Compute intersection-over-union for two convex polygons."""
    predicted = np.asarray(predicted, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float32).reshape(-1, 2)
    if len(predicted) < 3 or len(target) < 3:
        raise ValueError("Both polygons must contain at least three points")
    if cv2.contourArea(predicted) <= 0 or cv2.contourArea(target) <= 0:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(predicted, target)
    union = cv2.contourArea(predicted) + cv2.contourArea(target) - intersection
    return float(intersection / union) if union > 0 else 0.0


def corner_error(predicted: np.ndarray, target: np.ndarray) -> float:
    """Return mean point-to-point corner distance in pixels."""
    predicted = np.asarray(predicted, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target, dtype=np.float32).reshape(-1, 2)
    if predicted.shape != target.shape or len(predicted) == 0:
        raise ValueError("Predicted and target corners must have matching shapes")
    if len(predicted) == 4:
        predicted = order_corners(predicted)
        target = order_corners(target)
    return float(np.linalg.norm(predicted - target, axis=1).mean())


def _edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_item != hyp_item),
            ))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute character edit distance divided by reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _edit_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute word edit distance divided by reference word count."""
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    if not reference_words:
        return 0.0 if not hypothesis_words else 1.0
    return _edit_distance(reference_words, hypothesis_words) / len(reference_words)


def field_accuracy(
    references: Mapping[str, str],
    predictions: Mapping[str, str],
) -> float:
    """Compute exact-match accuracy across fields present in the references."""
    if not references:
        return 0.0
    return sum(
        str(predictions.get(key, "")) == str(value)
        for key, value in references.items()
    ) / len(references)


def evaluate_dataset(
    predictions: Sequence[Mapping[str, object]],
    references: Sequence[Mapping[str, object]],
) -> Mapping[str, float]:
    """Aggregate geometry, OCR, and field metrics for aligned image records."""
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have equal lengths")
    if not predictions:
        return {
            "mean_iou": 0.0,
            "mean_corner_error_px": 0.0,
            "character_error_rate": 0.0,
            "word_error_rate": 0.0,
            "field_accuracy": 0.0,
        }

    ious = []
    corner_errors = []
    field_refs: dict[str, list[str]] = {}
    field_hyps: dict[str, list[str]] = {}
    matched_fields = 0
    total_fields = 0

    for prediction, reference in zip(predictions, references):
        predicted_corners = prediction.get("corners")
        target_corners = reference.get("corners")
        if predicted_corners is not None and target_corners is not None:
            ious.append(intersection_over_union(predicted_corners, target_corners))
            corner_errors.append(corner_error(predicted_corners, target_corners))
        else:
            ious.append(0.0)

        predicted_fields = prediction.get("fields", {})
        target_fields = reference.get("fields", {})
        if not isinstance(predicted_fields, Mapping) or not isinstance(target_fields, Mapping):
            continue
        for key, value in target_fields.items():
            ref_value = str(value)
            hyp_value = str(predicted_fields.get(key, ""))
            field_refs.setdefault(str(key), []).append(ref_value)
            field_hyps.setdefault(str(key), []).append(hyp_value)
            total_fields += 1
            matched_fields += ref_value == hyp_value

    references_text = [
        value for values in field_refs.values() for value in values
    ]
    predictions_text = [
        value for values in field_hyps.values() for value in values
    ]
    reference_text = " ".join(references_text)
    prediction_text = " ".join(predictions_text)
    return {
        "mean_iou": float(np.mean(ious)),
        "mean_corner_error_px": (
            float(np.mean(corner_errors)) if corner_errors else 0.0
        ),
        "character_error_rate": character_error_rate(reference_text, prediction_text),
        "word_error_rate": word_error_rate(reference_text, prediction_text),
        "field_accuracy": matched_fields / total_fields if total_fields else 0.0,
    }


def _normalise_field(key: str, value: object) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().upper()
    if key in DATE_FIELDS:
        return re.sub(r"[\s./-]+", "/", text)
    if key == "licence_number":
        return re.sub(r"[^A-Z0-9]", "", text)
    return text


def evaluate_split(
    split: str,
    data_dir: Path,
    iou_threshold: float,
) -> tuple[dict, list[dict]]:
    image_dir = data_dir / split
    annotation_dir = data_dir / "annotations"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image split directory not found: {image_dir}")

    rows = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        annotation_path = annotation_dir / f"{image_path.stem}.json"
        if not annotation_path.is_file():
            log.warning("No annotation for %s; skipping", image_path.name)
            continue

        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        target_corners = order_corners(
            np.asarray(annotation["corners"], dtype=np.float32)
        )
        target_fields = annotation.get("fields", {})
        result = process_image(str(image_path))
        row = {
            "image": image_path.name,
            "detected": bool(result.get("success")),
            "iou": 0.0,
            "corner_error_px": None,
            "field_matches": {},
        }
        if result.get("success"):
            predicted_corners = order_corners(
                np.asarray(result["corners"], dtype=np.float32)
            )
            row["iou"] = intersection_over_union(predicted_corners, target_corners)
            row["corner_error_px"] = corner_error(predicted_corners, target_corners)
            predicted_fields = result["ocr"]["fields"]
        else:
            predicted_fields = {}

        row["field_matches"] = {
            key: _normalise_field(key, predicted_fields.get(key, ""))
            == _normalise_field(key, value)
            for key, value in target_fields.items()
        }
        row["detection_ok"] = row["iou"] >= iou_threshold
        row["end_to_end"] = bool(
            row["detection_ok"]
            and target_fields
            and all(row["field_matches"].values())
        )
        rows.append(row)

    if not rows:
        raise ValueError(
            f"No annotated images found in {image_dir}; add matching JSON files "
            f"to {annotation_dir}"
        )

    found = [row for row in rows if row["detected"]]
    fields = sorted({key for row in rows for key in row["field_matches"]})
    per_field = {}
    for field in fields:
        matches = [
            row["field_matches"][field]
            for row in rows
            if field in row["field_matches"]
        ]
        per_field[field] = {
            "accuracy": float(np.mean(matches)),
            "count": len(matches),
        }

    summary = {
        "split": split,
        "n_images": len(rows),
        "card_found_rate": len(found) / len(rows),
        "detection_success_rate": float(
            np.mean([row["detection_ok"] for row in rows])
        ),
        "mean_iou": float(np.mean([row["iou"] for row in rows])),
        "end_to_end_success_rate": float(
            np.mean([row["end_to_end"] for row in rows])
        ),
        "per_field": per_field,
    }
    found_with_errors = [row["corner_error_px"] for row in found]
    if found_with_errors:
        summary["mean_corner_error_px"] = float(np.mean(found_with_errors))
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--iou-threshold", type=float, default=0.90)
    args = parser.parse_args()
    if not 0.0 <= args.iou_threshold <= 1.0:
        parser.error("--iou-threshold must be between 0 and 1")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary, rows = evaluate_split(args.split, args.data_dir, args.iou_threshold)

    print(f"\n{args.split} results ({summary['n_images']} annotated images)")
    print(f"Card found:            {summary['card_found_rate']:.1%}")
    print(f"Detection IoU >= {args.iou_threshold:.2f}: "
          f"{summary['detection_success_rate']:.1%}")
    print(f"Mean IoU:              {summary['mean_iou']:.3f}")
    if "mean_corner_error_px" in summary:
        print(f"Mean corner error:     {summary['mean_corner_error_px']:.1f} px")
    print(f"End-to-end all fields: {summary['end_to_end_success_rate']:.1%}")
    if summary["per_field"]:
        print("Field accuracy:")
        for field, metrics in summary["per_field"].items():
            print(f"  {field:16s} {metrics['accuracy']:.1%} "
                  f"(n={metrics['count']})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"eval_{args.split}"
    csv_path = args.output_dir / f"{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow([
            "image", "detected", "iou", "corner_error_px",
            "end_to_end", "wrong_fields",
        ])
        for row in rows:
            wrong_fields = [
                key for key, matched in row["field_matches"].items() if not matched
            ]
            writer.writerow([
                row["image"],
                row["detected"],
                f"{row['iou']:.4f}",
                "" if row["corner_error_px"] is None
                else f"{row['corner_error_px']:.2f}",
                row["end_to_end"],
                ";".join(wrong_fields),
            ])
    summary_path = args.output_dir / f"{tag}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved metrics to {csv_path} and {summary_path}")


if __name__ == "__main__":
    main()
