# explainable-cxr

Code for a study of classification and attribution localization on VinDr-CXR chest X-rays.

- **RQ1:** does better classification imply better localization? ResNet-50 and DenseNet-121 controls are compared per finding.
- **RQ2:** does a location-aware loss `L = L_cls + λ·L_loc` (λ = 1) concentrate attribution maps on radiologist-annotated regions without degrading classification? Each guided ResNet-50, DenseNet-121 and ViT-GAP model is compared with a control trained identically except for the loss.

Localization is measured with Grad-CAM and occlusion using the Pointing Game, energy inside the box (EIB), IoU and box-occlusion drop, against a uniform map and an image-independent anatomical prior.

## Layout

```text
configs/        default.yaml and one config per control/guided model
data/protocols/ image IDs of the fixed train/validation split and protocol metadata
notebooks/      exploratory data analysis
scripts/        data preparation, training, evaluation, RQ analysis
src/analysis/   RQ1/RQ2 tables and reports
src/data/       consensus labels, preprocessing, dataset, protocol
src/losses/     weighted BCE and the localization loss
src/metrics/    classification and localization metrics, bootstrap statistics
src/models/     model factory, CAM forward pass, ViT-GAP
src/training/   epoch engine
src/xai/        Grad-CAM, occlusion, anatomical prior, localization evaluation
tests/          unit tests
```

## Setup

`requirements.txt` pins PyTorch `2.7.0+cu126` and torchvision `0.22.0+cu126` (CUDA 12.6).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On another CUDA version, install a matching PyTorch first, then `pip install -r requirements-common.txt`.

## Data

VinDr-CXR is distributed under the PhysioNet credentialed license, so this repository contains no images or annotations, only image IDs and aggregate metadata in [`data/protocols/vindr_s8515_exttest_v1`](data/protocols/vindr_s8515_exttest_v1).

1. Copy `.env.example` to `.env`, fill in your Kaggle credentials, and download the 1024-px JPEG version of the dataset (images and `train.csv`) into `data/raw`:

   ```bash
   python scripts/prepare_data.py
   ```

2. Download `annotations_test.csv` of VinDr-CXR from PhysioNet, save it as `data/raw/test_source.csv`, and convert it to the 1024-px coordinates:

   ```bash
   python scripts/prepare_test_annotations.py
   ```

3. Build the label manifests and preprocess the images. The split is read from the committed `split_assignments.csv`; no new split is drawn.

   ```bash
   python scripts/build_manifest.py --config configs/default.yaml
   python scripts/preprocess.py --config configs/default.yaml --overwrite
   python scripts/preprocess_external_test.py --config configs/default.yaml --overwrite
   python scripts/verify_data_protocol.py --config configs/default.yaml
   ```

Protocol:

- 12,750 training and 2,250 validation images from the 15,000-image development set; labels are the majority vote of three radiologists, and the localization target is the union of their boxes.
- The official 3,000-image test set with consensus labels, disjoint from training and validation, used only for the final evaluation.
- 14 findings; `No finding` images are negatives for every class.

## Training

| Config | Model | λ | Recipe |
| --- | --- | --- | --- |
| `resnet50_baseline.yaml` / `resnet50_location.yaml` | ResNet-50 | 0 / 1 | lr 1e-4, wd 1e-4, 12 epochs, patience 3 |
| `densenet121_baseline.yaml` / `densenet121_location.yaml` | DenseNet-121 | 0 / 1 | same as ResNet-50 |
| `vit_gap_baseline.yaml` / `vit_gap_location.yaml` | ViT-GAP | 0 / 1 | lr 2e-5, wd 0.05, 30 epochs, patience 5 |

All runs use AdamW, mixed precision, batch size 16 and no augmentation. The checkpoint with the best validation macro-AUROC is kept, and per-class thresholds that maximize validation F1 are stored with it. Set the seed with `seed:` in the config.

```bash
python scripts/train.py \
  --config configs/resnet50_location.yaml \
  --checkpoint-dir outputs/runs/r50_l1_s42/ckpt \
  --result-dir outputs/runs/r50_l1_s42/res
```

Add `--resume <checkpoint-dir>/last.pt` to resume.

ViT-GAP (`src/models/vit_gap.py`) keeps the ImageNet ViT-B/16 backbone but classifies from the mean of per-patch logits instead of the CLS token, so its 14×14 class activation map works with the localization loss, Grad-CAM and the metrics in the same way as a CNN.

`scripts/run_extensions.py` queues the follow-up runs (λ sweep on validation, alternative targets, extra seeds) and generates their configs in `configs/ext/`.

## Evaluation

Classification on the test set, with the validation-tuned thresholds:

```bash
python scripts/evaluate.py \
  --config configs/resnet50_location.yaml \
  --checkpoint outputs/runs/r50_l1_s42/ckpt/best.pt \
  --output-dir outputs/runs/r50_l1_s42/cls_test --split test
```

Localization on the test set:

```bash
python scripts/evaluate_localization.py \
  --config configs/resnet50_location.yaml \
  --checkpoint outputs/runs/r50_l1_s42/ckpt/best.pt \
  --output-dir outputs/runs/r50_l1_s42/loc_test_occlusion \
  --split test --test-only --iou-threshold 0.30 \
  --method occlusion --box-occlusion
```

- `--method gradcam` uses the last feature map. With global average pooling and a linear head this equals the map that the localization loss optimizes, so Grad-CAM is not independent of the loss; occlusion is the independent check.
- `--box-occlusion` records the logit drop when the inside or the outside of the box is hidden.
- The anatomical prior (mean training union mask per finding) is cached in `outputs/priors/train_union_prior.npz`.

## RQ analysis

```bash
python scripts/rq_analysis.py outputs/runs --output-dir outputs/rq
python scripts/verify_metrics.py outputs/runs
```

RQ1 uses the CNN controls (`--rq1-models`, default `resnet50,densenet121`); RQ2 pairs every guided run with its control. `verify_metrics.py` recomputes AUROC and AP from the saved predictions and checks the localization records.

## Tests

```bash
python -m pytest -q
```

## Reproducibility

- Checkpoints are bound to the model name, the order of the 14 findings, the protocol ID and the hash of the split assignment.
- The test set is never used to select λ, checkpoints or thresholds.
