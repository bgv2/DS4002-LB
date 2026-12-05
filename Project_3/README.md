# Flood Impact Scoring from Post-Hurricane Aerial Imagery

**Group:** LB: Learning Beyond  
**Leader:** Lyle Mora  
**Members:** Bhargav Garre Venkata  
**Course:** DS 4002, Section 002 — Professor Loreto Alonzi  

We evaluate semantic segmentation models to identify flooded regions and compute flood impact severity scores from post-hurricane aerial imagery. The study uses the FloodNet high-resolution aerial imagery dataset [1] (approximately 13 GB across training, validation, and test splits). Our primary goal is to achieve strong mean Intersection over Union (mIoU) and flooded-class segmentation performance while accounting for spatial and near-duplicate data leakage across evaluation splits.

For MI3, we completed the data audit: verifying image-mask pairing, checking for corrupt files, computing class distributions and image-level statistics, recording file checksums, and flagging possible near-duplicate images that appear in different splits.

## Repository contents

`Data/` holds dataset documentation, provenance metadata, the data dictionary, near-duplicate pair logs, file checksums, and access instructions for the external 13 GB dataset. `Scripts/` holds the source code that runs the full MI3 data audit in a single script. `Output/` holds the generated figures, data-audit tables, and summary reports. Supporting documentation is in [Data/README.md](Data/README.md), [Scripts/README.md](Scripts/README.md), and [Output/README.md](Output/README.md).

## 1. Software and platform

The analysis was run on Google Colab (Linux, Ubuntu) with Python 3.10+. Required add-on packages:

- NumPy
- pandas
- Matplotlib
- Pillow

The script also uses `wget` (preinstalled on Colab and most Linux systems) to download the dataset, and `gdown` only if the dataset link points to Google Drive. Install the Python packages with:

```bash
python -m pip install numpy pandas matplotlib pillow
```

Use `python3` instead of `python` if your environment requires it. A GPU is not needed for the MI3 data audit. The model training planned for MI4 will additionally use PyTorch and `segmentation_models_pytorch` [2], and the demo will use Gradio [3].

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
├── REFERENCES.MD
└── Scripts/
    ├── README.md
    └── 01_data_preprocessing.py
```

The raw dataset (about 13 GB) is too large for GitHub and is accessed externally via Dropbox (see `Data/raw/raw_data_pointers.txt`). The script writes all of its results into a single output folder; the files were then organized into the `Output/` subfolders shown above.

## 3. Instructions for reproducing the results

1. **Open the script in Google Colab** (recommended, since the script is written for Colab paths). Upload `Scripts/01_data_preprocessing.py`, or copy its contents into a notebook cell.

2. **Install the packages.** In a Colab cell, run:

   ```bash
   !pip install numpy pandas matplotlib pillow
   ```

3. **Choose where the dataset and outputs go.** By default the script downloads the dataset to `/content/floodnet` and saves outputs to a folder named `floodnet_outputs` in your Google Drive (it will ask you to connect Drive). To use different locations, set the environment variables `FLOODNET_ROOT` (an already extracted dataset) and `FLOODNET_OUT` (the output folder) before running.

4. **Download the dataset.** If the dataset is not already extracted, the script downloads the 13 GB archive from the [project Dropbox link](https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc?rlkey=ao2493wzl1cltonowjdbrnp7f&dl=1) and extracts it automatically. This takes a long time and needs about 26 GB of free disk space (the ZIP plus the extracted files). If the runtime disconnects, rerun the cell and the download resumes. See [Data/README.md](Data/README.md) for the expected directory structure.

5. **Run the script.**

   ```bash
   python Scripts/01_data_preprocessing.py
   ```

   The script verifies image-mask pairing, checks for corrupt files, computes class distributions and image-level statistics, records file checksums, flags possible near-duplicate image pairs across splits (72 candidate pairs in our run), and produces three figures and summary reports.

6. **Compare your results to ours.** Your output folder should contain the same files listed under `Output/` in the map above. Rerunning replaces files with the same names. Compare your numbers with `Output/Reports/summary.json` and `Output/Reports/numbers_for_report.txt`. File checksums are in `Data/checksums.json`.

## Planned for MI4

Model training, evaluation, and the interactive demo are not part of MI3 and are not yet in this repository. They will add scripts for training a segmentation model, computing mIoU, per-class IoU, percent flooded error and flood impact category agreement on both the full test set and a leakage-aware test subset, and a Gradio demo.

| Model / Split | Mean IoU (mIoU) | Flooded Class IoU | Percent Flooded MAE | Category Agreement |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Segmentation (Full Test) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Baseline Segmentation (Leakage-Aware Subset) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

## Decisions and limitations

* **External Data Hosting:** Due to GitHub file size limits, the 13 GB raw dataset cannot be committed to the repository. Reproducibility relies on the Dropbox archive and the paths documented in [Data/README.md](Data/README.md).
* **Near-Duplicate Spatial Leakage:** Post-hurricane UAV imagery often contains overlapping flight paths and near-identical frames. We flag candidate near-duplicates across splits using an image-hash distance threshold, so that MI4 results can be reported on both the standard test split and a leakage-aware subset.
* **Colab Dependency:** The script uses Colab-style paths (`/content/...`) by default and is intended to run in Google Colab.
* **MI3 Scope:** In line with MI3, the repository structure, metadata documentation, and data-audit pipeline are complete. Model training, hyperparameter tuning, final evaluation, and the Gradio demo are in progress toward MI4.

## License and attribution

The [LICENSE](LICENSE) provides MIT terms for project software. Third-party imagery and annotations keep their own source conditions and attribution requirements [1], as documented in [Data/README.md](Data/README.md).

## References

[1] M. Rahnemoonfar et al., "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, pp. 89644–89654, 2021.

[2] P. Yakubovskiy, "Segmentation Models PyTorch," GitHub repository, 2019. [Online]. Available: https://github.com/qubvel-org/segmentation_models.pytorch

[3] A. Abid et al., "Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild," arXiv:1906.02569, 2019.
