# `vindr_s8515_exttest_v1`

- Train: 12,750 images from the three-reader development set of VinDr-CXR.
- Validation: 2,250 images (`validation_ids.csv`).
- Test: the official 3,000-image VinDr-CXR test set with consensus labels, disjoint from train and validation, used only for final evaluation.

This folder holds only image IDs (`split_assignments.csv`, `validation_ids.csv`) and aggregate metadata. The label manifests (`train_manifest.csv`, `val_manifest.csv`, `external_test_manifest.csv`) are regenerated locally from the VinDr-CXR annotations; `checksums.json` lists the SHA-256 of the files that a correct regeneration produces.
