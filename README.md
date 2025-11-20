# Data-base-ultrasound

This repository contains a focused starter pipeline for training an AI model to
identify uterine horn diameters (left and right) and endometrium-related
thickness/luminal diameters from ultrasound images.

## Repository layout

- `src/dataset.py` – JSONL-backed dataset class that normalizes uterine horn
  bounding boxes and exposes endometrium measurements for model training.
- `src/model.py` – ResNet-based regression model that predicts uterine horn
  bounding boxes plus thickness and luminal diameter values.
- `scripts/train.py` – Training loop with train/validation split, checkpointing,
  and configurable backbones.
- `examples/sample_manifest.jsonl` – Example annotation manifest illustrating
  the expected label schema (paths are illustrative placeholders).

## Annotation schema

Annotations are stored as JSON Lines (one JSON object per line). Each entry must
provide the following keys:

```json
{
  "image_path": "images/<relative-path>.png",
  "uterine_horn_left_bbox": [x, y, width, height],
  "uterine_horn_right_bbox": [x, y, width, height],
  "endometrium_thickness_mm": 4.2,
  "luminal_diameter_mm": 9.1
}
```

- Bounding boxes are pixel coordinates in the original image and are normalized
to `[0, 1]` internally relative to the resized image dimensions.
- Measurements are floating-point millimeter values.

## Preparing data

1. Export or hand-label your ultrasound frames and save them under a common
   directory (e.g., `data/images/`).
2. Create a `manifest.jsonl` that follows the schema above. Consider scripting
   this step from your labeling tool output (e.g., CVAT, Label Studio, or a
   custom script that writes JSONL).
3. (Optional) Include QA scripts to check for missing images, invalid bounding
   boxes, or extreme measurement values before training.

## Training

Install dependencies (CPU-only versions are fine):

```bash
pip install -r requirements.txt
```

Run training with a manifest and image root:

```bash
python scripts/train.py manifest.jsonl data/images --epochs 20 --batch-size 8 --backbone resnet34 --pretrained
```

Key behaviors:

- Automatic train/validation split via `--val-split` (default `0.2`).
- Uses Smooth L1 loss for both bounding box regression and millimeter
  measurements.
- Saves the best checkpoint to `artifacts/uterine_measurements.pt`.
- Works on CPU or GPU depending on `torch.cuda.is_available()`.

## Extending the model

- **Backbones**: Switch between ResNet-18/34 with `--backbone`. Add new options
  by extending `_build_backbone` in `src/model.py`.
- **Augmentations**: Add flips, rotations, or contrast changes in
  `UltrasoundMeasurementDataset._build_transforms` to improve robustness while
  preserving anatomical correctness.
- **Additional targets**: If you annotate more anatomy (e.g., ovarian size),
  expand the prediction head dimensionality and update `compute_loss`.

## Sample workflow for uterine horn diameter QA

1. Run training on your labeled dataset.
2. Use the trained model to predict bounding boxes; denormalize them via
   `UltrasoundMeasurementDataset.denormalize_bbox` for review in your labeling
   UI.
3. Compare predicted diameters to sonographer measurements to flag cases for
   re-labeling and continual improvement.

## Dataset curation tips

- Capture both sagittal and transverse views if available; store the view type
  inside each JSON object if you want to train view-specific heads later.
- Balance examples across uterine sizes and gestational stages so the model sees
  sufficient diversity.
- When bounding boxes are ambiguous, include a `quality` flag in the JSON and
  filter low-quality samples during training.
