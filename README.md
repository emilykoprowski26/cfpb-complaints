# Can a Neural Network Sort Consumer Finance Complaints Better Than Word Counts?

**Team:** Emily Koprowski (solo) | **Course:** CSCI 357, Hunter College, Fall 2026 | **Track:** Text

**Result in one sentence:** DistilBERT got 82.5% test accuracy vs. 81.1% for TF-IDF + logistic regression, and it did better on the small products (like student loans and bank accounts), but it took about 7 minutes to train instead of 10 seconds, so it only partly earned its keep.

**Video:** 

https://drive.google.com/file/d/1rUp7TUTJJEoR2VDZPsm4uJy1bxLml23I/view?usp=drivesdk

**Kaggle Notebook:**

https://www.kaggle.com/code/emilykoprowski/cfpb-complaints

## What this project does

It reads a consumer's complaint to the CFPB and predicts which financial
product it is about (8 categories, like mortgage or debt collection). I compare
a first-half baseline (TF-IDF + logistic regression) with a second-half
network (DistilBERT, a pretrained transformer, fine-tuned in PyTorch). Both
use the same train/validation/test split, and the test set is only scored once,
at the end.

## 1. Get the data

Dataset: [Consumer Complaint Database](https://www.kaggle.com/datasets/selener/consumer-complaint-database)
on Kaggle (originally from the CFPB, public U.S. government data). The file is
`rows.csv` (about 860 MB), so it is not in this repo.

- **On Kaggle (what I used):** open a new Notebook, click *Add Data*, search
  "consumer complaint database" and add it. The scripts find the file
  automatically in `/kaggle/input`.
- **On your own computer:** download `rows.csv` from the Kaggle page (or with
  `kaggle datasets download -d selener/consumer-complaint-database`) and put it
  in a folder called `data/`, or set `DATA_PATH` at the top of
  `01_prepare_data.py` to its path.

## 2. Install

```
pip install -r requirements.txt
```

Python 3.10 or newer. Kaggle Notebooks already have all of these.
The network step needs a GPU and internet access (to download DistilBERT
from Hugging Face). In a Kaggle Notebook: Settings -> Accelerator -> GPU,
and Settings -> Internet -> On.

## 3. Run (in this order)

```
python 01_prepare_data.py   # load, clean, split once (seed 42), EDA plots
python 02_baseline.py       # TF-IDF + logistic regression
python 03_network.py        # DistilBERT (run1: settings as they are in the file)
python 04_evaluate.py       # test-set table, confusion matrices, errors
```

The settings for each script are constants at the top of the file (no
command-line options). For my second network run, I changed
`RUN_TAG = "run2"` and `LEARNING_RATE = 1e-5` in `03_network.py` and ran it
again (run1 overfit). Before step 4, set `RUN_TAG` in `04_evaluate.py` to the
run with the better *validation* score. To check that step 3 runs without
waiting for a full training, set `RUN_TAG = "smoke"` and `SUBSET = 200` first
(don't evaluate that run), then change them back.

Running the scripts writes everything to `outputs/`. The results from my run are included here in the main folder.

## What each file does

| File | What it does |
|---|---|
| `common.py` | Shared settings (seed 42, product merge list) and helper functions |
| `01_prepare_data.py` | Loads the CSV, drops complaints with no narrative, merges renamed products into 8 categories, removes the XXXX redactions, takes a random 20,000, splits 70/15/15 (stratified, seed 42), and makes the EDA plots |
| `02_baseline.py` | TF-IDF (20,000 words) + logistic regression; picks C on the validation set |
| `03_network.py` | Fine-tunes DistilBERT with dropout, weight decay (AdamW) and early stopping on validation loss; saves loss curves and predictions |
| `04_evaluate.py` | Scores both models on the test set; makes the comparison table, confusion matrices, per-product recall chart and error analysis |

## Hardware and time

- Data prep: about a few minutes on the Kaggle CPU. Baseline: about 10 seconds to train.
- DistilBERT (4 epochs max, 20,000 complaints, 256 tokens): about 7 minutes (417 seconds for run1) on a Kaggle Tesla T4.
- Trained weights are not included (about 250 MB); rerunning step 3 recreates them.

## Notes

- The split files and error examples contain complaint text, so they are not
  committed (see `.gitignore`). Running step 1 recreates them exactly,
  because the seed is fixed.
- CFPB removes personal details before posting complaints, but I still checked
  any example text before showing it.
