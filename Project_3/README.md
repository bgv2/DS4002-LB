# Flood Impact Scoring from Post-Hurricane Aerial Imagery

**Group:** LB: Learning Beyond  
**Leader:** Lyle Mora  
**Members:** Bhargav Garre Venkata  
**Course:** DS 4002, Section 002 — Professor Loreto Alonzi  

We evaluate semantic segmentation models to identify flooded regions and compute flood impact scores from post-hurricane aerial imagery. The study uses the FloodNet Supervised v1.0 dataset [1]: 2,343 drone images with pixel masks (10 classes) taken after Hurricane Harvey in Fort Bend County, Texas, about 13 GB, split 1,445 / 450 / 448 into train / validation / test. We trained a U-Net with an ImageNet-pretrained ResNet-34 encoder and compared it with a ResNet-18 baseline [2], [3], while accounting for near-duplicate leakage across splits.

**Status:** The data audit, model training, and test evaluation are complete. **Our goal (test mIoU of at least 0.60) was not met:** the best model reached 0.311 test mIoU. It learned the common classes but not flooded buildings or roads. A local Gradio demo is available for interactive inference.

## Repository contents

`Data/` holds dataset documentation (metadata README, data dictionary, provenance), near-duplicate pair logs, checksums, and access instructions for the external 13 GB dataset. `Scripts/` holds two Colab notebooks (data audit and U-Net training/evaluation), the Gradio demo, and `requirements.txt`. `Output/` holds generated figures, data-audit tables, evaluation metrics, and reports. `Model_Checkpoints/` holds trained model files. Supporting documentation is in [Data/README.md](Data/README.md), [Scripts/README.md](Scripts/README.md), and [Output/README.md](Output/README.md).

## Data size and access note

The FloodNet dataset is about 13 GB (2,343 images with masks) and **cannot be stored in this repository** because of GitHub's file size limits. Anyone who cannot download or extract the full dataset (for example, because of limited disk space, storage, or time) can still check our work by inspecting the saved results. Every result we report is saved in `Output/` (tables, figures, and reports), and `Data/checksums.json` lists the file checksums for the dataset we used, so you can compare them against your own copy of FloodNet without rerunning the analysis.

Full reproduction requires the complete dataset, about 26 GB of free disk space (the ZIP plus the extracted files), and a GPU for training. See Section 3 for the steps.

## 1. Software and platform

The analysis was run on Google Colab (Linux, Ubuntu) with its default Python 3 and a Colab GPU for training. The data audit alone needs no GPU.

Required add-on packages: PyTorch and torchvision, `segmentation_models_pytorch` [3], NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow, OpenCV, and Gradio. The notebook also uses `wget` to download the dataset (preinstalled on Colab). Install the latest versions of the packages with:

```bash
python -m pip install torch torchvision segmentation-models-pytorch numpy pandas scipy scikit-learn matplotlib pillow opencv-python gradio
```

The exact versions of all packages used are listed in [`Scripts/requirements.txt`](Scripts/requirements.txt). To install those exact versions instead, run:

```bash
python -m pip install -r Scripts/requirements.txt
```

Use these versions if you want to reproduce our numbers as closely as possible, since newer or older versions of PyTorch and `segmentation_models_pytorch` may give slightly different results. Use `python3` instead of `python` if your environment requires it.

## 2. Documentation map

```text
Project_3/
├── Data/
│   ├── README.md
│   ├── checksums.json
│   ├── near_duplicate_pairs.csv
│   └── raw/
│       └── raw_data_pointers.txt
├── LICENSE
├── Model_Checkpoints/
│   ├── resnet34_lr1e-04/
│   │   └── best.pt
│   └── resnet34_lr3e-04/
│       └── best.pt
├── Output/
│   ├── Dataset_Tables/
│   │   ├── class_distribution.csv
│   │   ├── class_distribution_by_split.csv
│   │   ├── corrupt_files.csv
│   │   ├── image_level_stats.csv
│   │   ├── pair_inventory.csv
│   │   ├── pairing_problems.csv
│   │   └── possible_cross_split_duplicates.csv
│   ├── EDA_Figures/
│   │   ├── fig1_class_distribution.png
│   │   ├── fig2_sample_image_mask.png
│   │   └── fig3_percent_flooded.png
│   ├── README.md
│   └── Reports/
│       ├── numbers_for_report.txt
│       └── summary.json
├── README.md
└── Scripts/
    ├── README.md
    ├── gradio_demo.py
    ├── FloodNet_Data_Analysis.ipynb
    ├── floodnet_unet_analysis.ipynb
    └── requirements.txt
```

The raw dataset (about 13 GB) is not in the repository; see the data size note above. The notebooks write results to an output folder; the files were then sorted into the `Output/` subfolders shown above.

## 3. Instructions for reproducing the results

The notebooks are written for Google Colab, so these steps assume Colab. Run the data audit notebook for audit outputs, and the U-Net notebook for model training and evaluation.

| Step | Action | Expected result |
|---|---|---|
| 1 | Download `Scripts/FloodNet_Data_Analysis.ipynb` and `Scripts/floodnet_unet_analysis.ipynb` from this repository. Open each in [colab.research.google.com](https://colab.research.google.com) using **File > Upload notebook**. | Both notebooks open. |
| 2 | Choose **Runtime > Change runtime type** and select a GPU. | A GPU is attached. |
| 3 | Upload `Scripts/requirements.txt` using the file panel on the left, then run `!pip install -r requirements.txt` in a cell. | Packages install at the versions we used. |
| 3b | **If you cannot download the 13 GB dataset,** skip steps 4 and 5 and use the saved results in `Output/` instead (see the data size note). | You can check our reported numbers against `Output/Reports/summary.json` and `Output/Dataset_Tables/overall_evaluation_metrics.csv`. |
| 4 | Run the first cell (setup). Allow Google Drive access when prompted. | Downloads the 13 GB dataset from the [Dropbox link](https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&dl=1), extracts it, and prints `data: <path>` and `outputs: <path>`. |
| 5 | Run `FloodNet_Data_Analysis.ipynb` for the audit, then run `floodnet_unet_analysis.ipynb` for model training and evaluation. In each, choose **Runtime > Run all** (or run the cells in order). | The audit checks 2,343 image-mask pairs, corrupt files, and candidate near-duplicates. The U-Net notebook trains the ResNet-34 and ResNet-18 models, tunes on validation, scores the test split, and writes model results. |
| 6 | Compare your results with ours. | Test mIoU of about 0.311 (ResNet-34) and 0.257 (ResNet-18), matching the results table below. |

**Time and space:** The download and extraction need about 26 GB of free disk space, and the dataset is 13 GB, so the download and extraction take a while. Training two models also takes a while on a GPU. If the runtime disconnects, rerun the setup cell; `wget` resumes a partial download.

**Reproducibility notes:** The notebooks use fixed random seeds. Checksums are in `Data/checksums.json`. Near-duplicate candidates were flagged using an image-hash Hamming distance threshold of 8 and are candidates for review, not confirmed duplicates. Results may differ slightly on different GPUs or library versions.

## 4. Use the Gradio demo

The demo runs locally and does not need the FloodNet dataset. It does need the trained checkpoint in `Model_Checkpoints/resnet34_lr1e-04/best.pt`.

1. From the repository root, install the pinned packages:

   ```bash
   python -m pip install -r Project_3/Scripts/requirements.txt
   ```

2. Start the app:

   ```bash
   python Project_3/Scripts/gradio_demo.py
   ```

3. Open `http://127.0.0.1:7860` in a browser, upload a post-flood aerial image, and click **Analyze image**. The page returns a color overlay, a class mask, a class-color legend, the predicted flooded-area percentage, and a low/moderate/high category. The score counts flooded buildings, flooded roads, and water among all predicted non-background pixels. It is a model estimate; this model performs poorly on the rare flooded-building and flooded-road classes.

The app uses CUDA when available, then Apple MPS, then CPU. Optional launch flags include `--checkpoint PATH` for another compatible checkpoint, `--host HOST` to change the bind address, and `--port PORT` to change the default port. The default binds to localhost only.

## Results

| Model | Test mIoU | Whole-image flood error (percentage points) | Impact category accuracy |
| :--- | :---: | :---: | :---: |
| U-Net, ResNet-34 encoder | 0.311 | 7.0 | 81% |
| U-Net, ResNet-18 encoder (baseline) | 0.257 | 9.8 | 75% |

Per-class test IoU for the ResNet-34 model: Grass 0.80, Dry road 0.66, Tree 0.56, Dry building 0.55, Water 0.54, and 0.00 for Flooded building, Flooded road, Vehicle, Pool, and Background. See `Output/Dataset_Tables/per_class_iou_summary.csv` and `overall_evaluation_metrics.csv`.

For model evaluation, whole-image percent flooded is the share of non-background pixels labeled as flooded building, flooded road, or water. Its categories are low (<10%), moderate (10% to <30%), and high (≥30%). The data audit separately reports building-only and road-only percentages, each defined as flooded pixels divided by flooded plus non-flooded pixels for that object type, with low (<20%), moderate (20-50% inclusive), and high (>50%) categories. These scores have different denominators and answer different questions.

## Deviations from the plan (MI2)

1. **Impact score definition.** MI2 registered separate building and road percent-flooded scores with category cutoffs of 20% and 50%. The data audit uses those cutoffs per object type. Model evaluation instead scored whole-image percent flooded (flooded buildings, roads, and water among non-background pixels) with cutoffs of 10% and 30%. Because the model score has a different scope and denominator, we did not measure the registered building-only error goal (within 10 points) and cannot claim it.
2. **Separate analysis notebooks.** Data auditing is in `FloodNet_Data_Analysis.ipynb`; model training and evaluation are in `floodnet_unet_analysis.ipynb`.

## Decisions and limitations

* **Official splits kept.** We kept FloodNet's published train/validation/test split and documented 72 candidate near-duplicate pairs across splits, because the flight IDs needed to group adjacent frames are unavailable. Test scores may therefore be optimistic.
* **Rare classes.** Flooded buildings are only 1.84% of pixels, and 56% of images contain no buildings. The model did not learn flooded buildings or roads.
* **One storm.** All data come from Hurricane Harvey, so results may not carry over to other storms.
* **Resolution.** Half-resolution images may hurt small classes such as vehicles and pools.
* **Labels.** Human annotations involve judgment.
* **Full dataset not reproducible by everyone.** The 13 GB dataset could not be included or easily rerun by every reader. We provide checksums and all saved outputs so results can be checked without the download. If the Dropbox link does not serve a valid ZIP archive, the notebook raises an error; in that case, download FloodNet from its original source [1] and set `FLOODNET_ROOT` to the extracted folder.

## Future work

Oversample flooded tiles and use full-resolution crops, score each building individually, and test on other storms and regions.

## License and attribution

The [LICENSE](LICENSE) provides MIT terms for project code and documentation. The FloodNet data are licensed under CDLA-Permissive 1.0 [4] and are not redistributed here; see [Data/README.md](Data/README.md).

## References

[1] M. Rahnemoonfar et al., "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, pp. 89644–89654, 2021.

[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in *Proc. MICCAI*, 2015.

[3] P. Iakubovskii, "Segmentation Models PyTorch," GitHub repository, 2019. [Online]. Available: https://github.com/qubvel-org/segmentation_models.pytorch

[4] Linux Foundation, "Community Data License Agreement – Permissive, Version 1.0." [Online]. Available: https://cdla.dev/permissive-1-0/. Accessed: Dec. 4, 2026.
