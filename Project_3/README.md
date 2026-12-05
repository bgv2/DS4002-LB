# Flood Impact Scoring from Post-Hurricane Aerial Imagery

**Group:** LB: Learning Beyond  
**Leader:** Lyle Mora  
**Members:** Bhargav Garre Venkata  
**Course:** DS 4002, Section 002 — Professor Loreto Alonzi  

We evaluate semantic segmentation models to identify flooded regions and compute flood impact scores from post-hurricane aerial imagery. The study uses the FloodNet Supervised v1.0 dataset [1]: 2,343 drone images with pixel masks (10 classes) taken after Hurricane Harvey in Fort Bend County, Texas, about 13 GB, split 1,445 / 450 / 448 into train / validation / test. We trained a U-Net with an ImageNet-pretrained ResNet-34 encoder and compared it with a ResNet-18 baseline [2], [3], while accounting for near-duplicate leakage across splits.

**Status:** The data audit, model training, and test evaluation are complete. **Our goal (test mIoU of at least 0.60) was not met:** the best model reached 0.311 test mIoU. It learned the common classes but not flooded buildings or roads. The Gradio demo is future work.

## Repository contents

`Data/` holds dataset documentation (metadata README, data dictionary, provenance), near-duplicate pair logs, checksums, and access instructions for the external 13 GB dataset. `Scripts/` holds the source code for data preparation, training, and evaluation. `Output/` holds generated figures, data-audit tables, evaluation metrics, and reports. `Model_Checkpoints/` holds trained model files. Supporting documentation is in [Data/README.md](Data/README.md), [Scripts/README.md](Scripts/README.md), and [Output/README.md](Output/README.md).

## 1. Software and platform

The analysis was run on Google Colab (Linux, Ubuntu) with Python 3.10+ and a GPU (Colab [FILL IN: T4 / A100]) for training. Required add-on packages: PyTorch and torchvision, `segmentation_models_pytorch` [3], NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow, and OpenCV. The data audit alone needs only NumPy, pandas, Matplotlib, and Pillow, and runs without a GPU. It also uses `wget` to download the dataset (preinstalled on Colab). Install the packages with:

```bash
python -m pip install torch torchvision segmentation-models-pytorch numpy pandas scipy scikit-learn matplotlib pillow opencv-python
```

Use `python3` instead of `python` if your environment requires it.

## 2. Documentation map

```text
Project_3/
├── Data/
│   ├── README.md
│   ├── checksums.json
│   ├── data_dictionary.csv
│   ├── near_duplicate_pairs.csv
│   ├── provenance.json
│   ├── quality_report.json
│   └── raw/
│       ├── image_metadata.json
│       └── raw_data_pointers.txt
├── LICENSE
├── Model_Checkpoints/
│   └── [FILL IN: checkpoint file names]
├── Output/
│   ├── Dataset_Tables/
│   │   ├── class_distribution.csv
│   │   ├── class_distribution_by_split.csv
│   │   ├── corrupt_files.csv
│   │   ├── image_level_stats.csv
│   │   ├── overall_evaluation_metrics.csv
│   │   ├── pair_inventory.csv
│   │   ├── pairing_problems.csv
│   │   ├── per_class_iou_summary.csv
│   │   └── possible_cross_split_duplicates.csv
│   ├── EDA_Figures/
│   │   ├── fig1_class_distribution.png
│   │   ├── fig2_sample_image_mask.png
│   │   ├── fig3_percent_flooded.png
│   │   └── segmentation_examples.png
│   ├── README.md
│   ├── Reports/
│   │   ├── numbers_for_report.txt
│   │   └── summary.json
│   └── predictions/
├── README.md
├── REFERENCES.md
└── Scripts/
    ├── README.md
    ├── 01_data_preprocessing.py
    └── [FILL IN: training/evaluation notebook or script name]
```

The raw dataset (about 13 GB) is too large for GitHub and is accessed externally via Dropbox (see `Data/raw/raw_data_pointers.txt`). Only keep lines for files that are actually in the repository.

## 3. Instructions for reproducing the results

The code is written for Google Colab, so these steps assume Colab.

| Step | Action | Expected result |
|---|---|---|
| 1 | Open [colab.research.google.com](https://colab.research.google.com), create a notebook, and set **Runtime > Change runtime type** to a GPU. | A GPU is attached. |
| 2 | Upload the files in `Scripts/` using the file panel on the left. | Files appear under `/content/`. |
| 3 | Run `!pip install torch torchvision segmentation-models-pytorch numpy pandas scipy scikit-learn matplotlib pillow opencv-python`. | Packages install or report "already satisfied". |
| 4 | Run `%run 01_data_preprocessing.py`. Allow Google Drive access when prompted. | Downloads the 13 GB dataset from the [project Dropbox link](https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&dl=1), extracts it, and writes the audit tables and figures. The audit finds 2,343 image-mask pairs, 0 corrupt files, and 72 candidate cross-split near-duplicate pairs. |
| 5 | Run [FILL IN: training/evaluation script or notebook name]. | Trains the ResNet-34 and ResNet-18 U-Nets on 512 × 512 tiles of half-resolution images, tunes on validation, scores the test split once, and saves checkpoints, per-class IoU, and overall metrics. |
| 6 | Compare your results with ours. | Test mIoU of about 0.311 (ResNet-34) and 0.257 (ResNet-18); see the results table below. |

**Time and space:** The download and extraction need about 26 GB of free disk space and take [FILL IN] minutes. Training took about [FILL IN] hours on [FILL IN GPU]. If the runtime disconnects, rerun the download cell; `wget` resumes.

**Reproducibility notes:** The script uses a fixed random seed (4002). Checksums are in `Data/checksums.json`. Near-duplicate candidates were flagged using an image-hash Hamming distance threshold of 8 and are candidates for review, not confirmed duplicates. Results may differ slightly on different GPUs or library versions.

## Results

| Model | Test mIoU | Whole-image flood error (percentage points) | Impact category accuracy |
| :--- | :---: | :---: | :---: |
| U-Net, ResNet-34 encoder | 0.311 | 7.0 | 81% |
| U-Net, ResNet-18 encoder (baseline) | 0.257 | 9.8 | 75% |

Per-class test IoU for the ResNet-34 model: Grass 0.80, Dry road 0.66, Tree 0.56, Dry building 0.55, Water 0.54, and 0.00 for Flooded building, Flooded road, Vehicle, Pool, and Background. See `Output/Dataset_Tables/per_class_iou_summary.csv` and `overall_evaluation_metrics.csv`. Results on the subset with flagged near-duplicates removed: [FILL IN].

The impact score is the percent flooded, defined as flooded pixels divided by flooded plus non-flooded pixels, with categories low, moderate, and high.

## Deviations from the plan (MI2)

1. **Impact score definition.** MI2 registered separate building and road percent-flooded scores with category cutoffs of 20% and 50%. The notebook scored whole-image percent flooded (flooded buildings, roads, and water) with cutoffs of 10% and 30%. We therefore did not measure the building-only error goal (within 10 points) as registered and cannot claim it.
2. **Scripts.** The audit, training, and evaluation are combined into [FILL IN: number] files rather than separate scripts per stage.

## Decisions and limitations

* **Official splits kept.** We kept FloodNet's published train/validation/test split and documented 72 candidate near-duplicate pairs across splits, because flight IDs needed to group adjacent frames are unavailable. Test scores may therefore be optimistic.
* **Rare classes.** Flooded buildings are only 1.84% of pixels, and 56% of images contain no buildings. The model did not learn flooded buildings or roads.
* **One storm.** All data come from Hurricane Harvey, so results may not carry over to other storms.
* **Resolution.** Half-resolution images may hurt small classes such as vehicles and pools.
* **Labels.** Human annotations involve judgment.
* **External data hosting.** The 13 GB dataset is not in the repository; see [Data/README.md](Data/README.md).

## Future work

Oversample flooded tiles and use full-resolution crops, score each building individually, test on other storms and regions, and finish the Gradio demo for responder triage.

## License and attribution

The [LICENSE](LICENSE) provides MIT terms for project code and documentation. The FloodNet data are licensed under CDLA-Permissive 1.0 [4] and are not redistributed here; see [Data/README.md](Data/README.md).

## References

[1] M. Rahnemoonfar et al., "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, pp. 89644–89654, 2021.

[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in *Proc. MICCAI*, 2015.

[3] P. Iakubovskii, "Segmentation Models PyTorch," GitHub repository, 2019. [Online]. Available: https://github.com/qubvel-org/segmentation_models.pytorch

[4] Linux Foundation, "Community Data License Agreement – Permissive, Version 1.0." [FILL IN: URL]
