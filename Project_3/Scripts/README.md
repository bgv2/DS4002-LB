# Scripts

All analysis code is in one Google Colab notebook:

| File | Purpose |
|---|---|
| `FloodNet_Data_Analysis.ipynb` | Downloads FloodNet, audits the data (pairing, corrupt files, class distribution, checksums, near-duplicate flagging), trains the ResNet-34 and ResNet-18 U-Nets, evaluates them on the test split, and writes the tables, figures, and reports. |
| `requirements.txt` | Exact package versions used. |

## How to run

1. Open the notebook in Google Colab (**File > Upload notebook**) and choose a GPU runtime.
2. Install the packages: upload `requirements.txt` and run `!pip install -r requirements.txt`.
3. Run the cells in order (**Runtime > Run all**). The first cell downloads the 13 GB dataset and asks for Google Drive access, where outputs are saved.

Full step-by-step instructions and expected results are in the top-level [README](../README.md). The notebook uses a fixed random seed (4002).
