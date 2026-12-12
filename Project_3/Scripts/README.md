# Scripts

Analysis code is in two Google Colab notebooks:

| File | Purpose |
|---|---|
| `FloodNet_Data_Analysis.ipynb` | Downloads FloodNet and audits the data (pairing, corrupt files, class distribution, checksums, near-duplicate flagging); writes the audit tables and figures. |
| `floodnet_unet_analysis.ipynb` | Preprocesses FloodNet, trains the ResNet-34 and ResNet-18 U-Nets, evaluates them on the test split, and writes model results and reports. |
| `requirements.txt` | Exact package versions used. |

## How to run

1. Open the notebook you want to run in Google Colab (**File > Upload notebook**) and choose a GPU runtime. Run `FloodNet_Data_Analysis.ipynb` for the data audit or `floodnet_unet_analysis.ipynb` for model training and evaluation.
2. Install the packages: upload `requirements.txt` and run `!pip install -r requirements.txt`.
3. Run the cells in order (**Runtime > Run all**). The first cell downloads the 13 GB dataset and asks for Google Drive access, where outputs are saved.

Full step-by-step instructions and expected results are in the top-level [README](../README.md). The notebook uses a fixed random seed (4002).
