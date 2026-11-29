# Licence Card Detection and OCR

A Python prototype that detects a licence card in an image, corrects its
perspective, preprocesses it, and uses EasyOCR to read card fields. Card
detection uses classical OpenCV image processing; it is not a trained detector.
Field extraction currently assumes the Sri Lankan licence layout configured in
`src/ocr.py`.

## Setup (Windows)

From the project directory, create and activate a virtual environment, then
install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

EasyOCR may download its pretrained model the first time it runs.

## Run on one image

```powershell
python -m src.pipeline --image "C:\path\to\your-image.jpg" --show
```

The pipeline writes a detected-card image, a rectified image, and OCR JSON into
`outputs\`. The JSON contains personal information: use mock or redacted images
for demonstrations, keep real outputs private, and do not commit real card
images or annotation files.

## Annotate and evaluate

Put images for one split in `data\val\` (or `data\train\` / `data\test\`). For
each image, create a matching annotation JSON in `data\annotations\` with its
four card corners in original-image pixel coordinates and the known fields:

```json
{
  "corners": [[10, 20], [500, 25], [495, 330], [8, 325]],
  "fields": {
    "licence_number": "A1234567",
    "date_of_birth": "17/04/1990",
    "expiry_date": "17/04/2030"
  }
}
```

The values above are examples only. Use ground truth for your own images and
keep the annotations private. To label images interactively, run:

```powershell
python annotate.py data\val
```

Then evaluate the pipeline against the annotations:

```powershell
python evaluate.py --split val
```

The evaluator reports card-found rate, card overlap (IoU), corner error,
per-field accuracy, and end-to-end accuracy. It saves aggregate metrics and a
per-image CSV under `outputs\`; these reports contain filenames and field names,
not the recognized field values. Use images reserved for validation when
comparing changes, and keep a separate test set for a final project result.

## Project layout

- `src/detect.py` — card candidate detection and corner refinement
- `src/rectify.py` — corner ordering and perspective correction
- `src/preprocess.py` — OCR image preprocessing
- `src/ocr.py` — EasyOCR integration and Sri Lankan card field parsing
- `src/pipeline.py` — single-image command-line pipeline
- `annotate.py` — interactive corner and field annotation tool
- `evaluate.py` — annotated-split metrics and report generation
- `tests/` — automated parser and metric tests
- `data/` — local, private images and annotations
- `outputs/` — generated images and evaluation reports

This is a course-project prototype, not a validated identity-document reader.
Review its results manually and report measured validation results rather than
claiming guaranteed extraction accuracy.

Run the unit tests with:

```powershell
python -m unittest discover -s tests -v
```
