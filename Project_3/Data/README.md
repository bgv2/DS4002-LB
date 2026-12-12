# FloodNet Data

Link to the dataset GitHub repository: https://github.com/BinaLab/FloodNet-Supervised_v1.0

This file documents the data used in this project (metadata). It is up to date with the final analysis and may differ slightly from our MI2 data plan.

## Data Summary

Our dataset contains 2,343 high-resolution drone images of Hurricane Harvey flooding, each paired with a pixel-level mask covering 10 classes, including flooded and non-flooded buildings and roads. Images are about 4000 x 3000 pixels. The images come in official training (1,445), validation (450), and test (448) sets, which we kept unchanged. We resized and cropped the images and trained a U-Net to predict a class for every pixel. The data audit reports separate building and road impact categories, while model evaluation reports a whole-image flood score; these are distinct measures and use different cutoffs (details below). The project tests whether segmentation can produce a reliable score, not whether it can assess damage in general. Results apply to Harvey imagery from Fort Bend County, Texas, and nearby areas, and may not carry over to other storms or regions; human-drawn labels may also contain errors.

The dataset is about 13 GB, so we did not download it to our own computers. It is hosted by the authors on Dropbox (the link is on the authors' GitHub page above), and we access it by loading it into temporary storage in Google Colab. The raw images and masks are **not** in this repository; see `raw/raw_data_pointers.txt`. Our notebook and results are kept in this GitHub repository, shared with the group members and instructor.

Key facts from our data audit (run on 2026-12-02):

- **Class shares of pixels:** Grass 55.2%, Tree 17.8%, Water 11.1%; flooded buildings 1.84% (non-flooded 3.18%); flooded roads 2.97% (non-flooded 5.59%); vehicles 0.18%; pools 0.20%.
- **Images with flooded objects:** 10.5% contain flooded buildings and 11.3% contain flooded roads.
- **Images without objects:** 1,314 of 2,343 (56%) contain no buildings, and 925 (39%) contain no roads. Only 14 of the 1,029 images with buildings are moderately flooded.
- **Possible near-duplicates:** 72 candidate pairs across splits (see Provenance).

Audit impact categories by split for buildings and roads separately (number of images; percent flooded is flooded pixels divided by flooded plus non-flooded pixels for that object type; low is under 20%, moderate is 20-50% inclusive, high is over 50%). These are ground-truth audit summaries. Model evaluation uses a separate whole-image measure and 10%/30% cutoffs; see the project README's impact-score definition and deviation note.

| Split | Building: high | low | moderate | no object | Road: high | low | moderate | no object |
|---|---|---|---|---|---|---|---|---|
| train | 138 | 487 | 8 | 812 | 160 | 703 | 2 | 580 |
| val | 45 | 150 | 2 | 253 | 52 | 223 | 1 | 174 |
| test | 42 | 153 | 4 | 249 | 48 | 228 | 1 | 171 |

## Provenance

We used the FloodNet Supervised v1.0 semantic segmentation release [1], which contains images taken with a DJI Mavic Pro drone at about 200 feet between August 30 and September 4, 2017, over Fort Bend County, Texas, and other areas hit by Hurricane Harvey. Each image is paired with a pixel-level mask labeled into 10 classes.

On November 12, 2026, we loaded the release into Google Colab from the Dropbox link on the authors' GitHub page, which gave 2,343 images and 2,343 masks. We kept the official train (1,445), validation (450), and test (448) folders unchanged and moved no files between splits. We verified that every image has exactly one mask with a matching filename, that mask values fall between 0 and 9, that image and mask sizes match, and that no files are corrupt; all four checks found no exceptions. We recorded file counts and a SHA-256 checksum for each folder in `checksums.json`, and since the data is reloaded into Colab each session, the checksums let us confirm every copy is identical.

We never modify the original files; resizing, cropping, and augmentation write to separate folders inside Colab and are not saved in this repository. The authors' repository does not document annotation quality checks, and a thumbnail comparison (image-hash Hamming distance threshold of 8) flagged 72 candidate near-duplicate pairs across splits, so label quality and split independence remain assumptions. The candidate pairs are listed in `near_duplicate_pairs.csv` and `../Output/Dataset_Tables/possible_cross_split_duplicates.csv`.

## License

FloodNet is freely downloadable from a Dropbox link provided by the authors and is released under the Community Data License Agreement, Permissive 1.0 [2]. The license allows the data to be used and shared for any purpose as long as the license notice stays with any shared copy, and the authors ask users to cite their paper [1], which we do. We do not redistribute the dataset; we link to the authors' repository instead. Our code and documentation are under the MIT license (see the top-level `LICENSE`).

## Ethical Statements

- The images show real residential neighborhoods affected by a disaster. At this resolution individual people are not identifiable, but homes and vehicles are visible. We use the images only for research and coursework and do not redistribute them.
- The data cover a single storm and region, so results may not carry over to other storms, regions, or building types.
- Labels were drawn by human annotators and involve judgment; no annotation quality checks are documented by the authors.
- Our models missed flooded buildings and roads almost completely, so they should not be used to make real emergency-response decisions.

## Data Dictionary

### Class labels (mask pixel values)

| ID | Class |
|---|---|
| 0 | Background |
| 1 | Building-flooded |
| 2 | Building-non-flooded |
| 3 | Road-flooded |
| 4 | Road-non-flooded |
| 5 | Water |
| 6 | Tree |
| 7 | Vehicle |
| 8 | Pool |
| 9 | Grass |

### Files

| File | Description |
|---|---|
| `checksums.json` | File counts and SHA-256 checksums for the dataset folders |
| `near_duplicate_pairs.csv` | Candidate near-duplicate image pairs across splits |
| `raw/raw_data_pointers.txt` | How to obtain the raw dataset |
| `../Output/Dataset_Tables/class_distribution.csv` | Share of pixels per class |
| `../Output/Dataset_Tables/class_distribution_by_split.csv` | Share of pixels per class in train, val, and test |
| `../Output/Dataset_Tables/image_level_stats.csv` | One row per image with image-level statistics |
| `../Output/Dataset_Tables/pair_inventory.csv` | Which image is paired with which mask |
| `../Output/Dataset_Tables/pairing_problems.csv` | Missing or mismatched masks (none found) |
| `../Output/Dataset_Tables/corrupt_files.csv` | Files that could not be opened (none found) |
| `../Output/Dataset_Tables/possible_cross_split_duplicates.csv` | Near-duplicate candidates across splits |

The class-label meanings are listed above. Column names in `image_level_stats.csv` describe image dimensions, split, and pixel-level class counts/shares.

## Explanatory Plots

![Share of pixels by class, overall and by split](../Output/EDA_Figures/fig1_class_distribution.png)

*Figure 1. Grass, trees, and water dominate the pixels. Flooded classes are rare.*

![Example photo and ground-truth mask](../Output/EDA_Figures/fig2_sample_image_mask.png)

*Figure 2. A sample photo and its ground-truth mask.*

![Percent flooded per image](../Output/EDA_Figures/fig3_percent_flooded.png)

*Figure 3. Distribution of percent flooded per image.*

## References

[1] M. Rahnemoonfar et al., "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, pp. 89644-89654, 2021.

[2] Linux Foundation, "Community Data License Agreement - Permissive, Version 1.0." [Online]. Available: https://cdla.dev/permissive-1-0/. Accessed: Dec. 4, 2026.
