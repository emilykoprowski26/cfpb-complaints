"""
Name: Emily Koprowski
Purpose: Shared settings and helper functions for my CSCI 357 final project
(sorting CFPB consumer complaints by product). The other scripts import this.
Resources: Lecture 9 (confusion matrix), Lecture 16 (train/validation/test
split), scikit-learn docs (precision and recall), matplotlib docs.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.metrics import accuracy_score

SEED = 42
SUBSET_SIZE = 20000
TEXT_COL = "text"
LABEL_COL = "product"
OUT_DIR = "outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")

# The CFPB renamed some products over the years, so the same kind of
# product shows up under two names. This merges them into one category.
# Anything not listed here (like "Other financial service") gets dropped.
MERGE = {
    "Credit reporting, credit repair services, or other personal consumer "
    "reports": "Credit reporting",
    "Credit reporting": "Credit reporting",
    "Debt collection": "Debt collection",
    "Mortgage": "Mortgage",
    "Student loan": "Student loan",
    "Credit card or prepaid card": "Credit or prepaid card",
    "Credit card": "Credit or prepaid card",
    "Prepaid card": "Credit or prepaid card",
    "Bank account or service": "Bank account",
    "Checking or savings account": "Bank account",
    "Consumer Loan": "Consumer, vehicle or payday loan",
    "Vehicle loan or lease": "Consumer, vehicle or payday loan",
    "Payday loan, title loan, or personal loan":
        "Consumer, vehicle or payday loan",
    "Payday loan": "Consumer, vehicle or payday loan",
    "Money transfer, virtual currency, or money service":
        "Money transfer or virtual currency",
    "Money transfers": "Money transfer or virtual currency",
    "Virtual currency": "Money transfer or virtual currency",
}


def ensure_dirs():
    """
    Makes the outputs folders if they aren't there yet.
    """
    os.makedirs(FIG_DIR, exist_ok=True)


def find_csv(path=None):
    """
    Returns the path to the complaints CSV. If a path is given, uses it.
    Otherwise looks in /kaggle/input and then in a local data/ folder.
    """
    if path is not None:
        return path
    files = []
    for pattern in ["/kaggle/input/**/*.csv", "data/**/*.csv"]:
        files = files + glob.glob(pattern, recursive=True)
    if len(files) == 0:
        raise FileNotFoundError(
            "No CSV found. Add the dataset on Kaggle, or put rows.csv in a "
            "data/ folder, or set DATA_PATH in 01_prepare_data.py")
    for file in files:
        if os.path.basename(file) == "rows.csv":
            return file
    return files[0]


def clean_name(name):
    """
    Makes a column name lowercase with underscores, so
    'Consumer complaint narrative' becomes 'consumer_complaint_narrative'.
    """
    return name.strip().lower().replace(" ", "_")


def load_raw(path):
    """
    Reads only the product and narrative columns (the other 16 aren't
    needed). Renames them to 'product' and 'text'. Returns the dataframe.
    """
    wanted = ["product", "consumer_complaint_narrative"]
    df = pd.read_csv(path, usecols=lambda c: clean_name(c) in wanted)
    df.columns = [clean_name(c) for c in df.columns]
    df = df.rename(columns={"consumer_complaint_narrative": TEXT_COL})
    return df


def load_splits():
    """
    Reads the train, validation and test files made by 01_prepare_data.py.
    """
    train = pd.read_csv(os.path.join(OUT_DIR, "train.csv"))
    val = pd.read_csv(os.path.join(OUT_DIR, "val.csv"))
    test = pd.read_csv(os.path.join(OUT_DIR, "test.csv"))
    return train, val, test


def get_scores(y_true, y_pred):
    """
    Returns accuracy, macro precision and macro recall. Macro means I work
    out precision and recall for each product and then average them, so
    the small products count as much as credit reporting.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, prec, rec


def plot_confusion(y_true, y_pred, classes, title, path):
    """
    Saves a confusion matrix heatmap. Each row is a true product and shows
    what share of those complaints got each prediction, so the diagonal is
    the recall for that product.
    """
    counts = confusion_matrix(y_true, y_pred, labels=classes)
    row_totals = np.maximum(counts.sum(axis=1, keepdims=True), 1)
    share = counts / row_totals

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted product")
    ax.set_ylabel("True product")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if share[i, j] > 0.5 else "black"
            ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center",
                    color=color, fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
