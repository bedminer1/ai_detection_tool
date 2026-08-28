# AI Detection Tool

Residual-aware image classification and manipulation localization built for the
TikTok TechJam AIGC-detection task.

The model is trained on SID_Set as three classes (`authentic`,
`fully_synthetic`, and `ai_tampered`). At evaluation and inference time, the two
AI classes are collapsed into a single binary AI result. A U-Net mask head is
trained simultaneously: authentic images use an empty mask, fully synthetic
images use a full mask, and tampered images use SID's supplied mask.

## Layout

```text
src/ai_detection/   model, preprocessing, inference, provenance
scripts/            training, evaluation, and prediction CLIs
models/             selected trained checkpoint
reports/            selected held-out evaluation
data/               local datasets (gitignored)
```

## Setup

```bash
uv sync
```

## Predict

```bash
uv run python scripts/predict.py image.jpg --mask-output predicted_mask.png
```

## Train

```bash
uv run python scripts/train.py
```

## Evaluate

Evaluation streams SID validation samples and reads held-out images directly
from the permitted WildFake archives. It never uses COCO val2017 or DALL-E
Advanced.

```bash
uv run python scripts/evaluate.py
```

Current results are stored in `reports/evaluation.json`.
