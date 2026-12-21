"""
Name: Emily Koprowski
Purpose: Step 1 of my CSCI 357 final project. Loads the CFPB complaints,
cleans them, makes the 70/15/15 split once (seed 42), and makes the three
summary plots for the EDA.
Resources: Lecture 16 (train/validation/test split),
Lecture 17 (logistic regression on features), scikit-learn docs for
TfidfVectorizer (TF-IDF isn't in the lectures) and train_test_split
(stratify), matplotlib docs for the plots.
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from common import (FIG_DIR, LABEL_COL, MERGE, OUT_DIR, SEED, SUBSET_SIZE,
                    TEXT_COL, ensure_dirs, find_csv, load_raw)

PRODUCTS_TO_SHOW = ["Debt collection", "Mortgage", "Student loan",
                    "Money transfer or virtual currency"]


# Leave as None on Kaggle (the file is found automatically). On your own
# computer, either put rows.csv in data/ or set this to its path.
DATA_PATH = None

def clean_text(text):
    """
    The CFPB hides private details (names, dates, account numbers) by
    replacing them with XXXX. Those aren't real words, so this removes them
    and squeezes extra spaces.
    """
    text = re.sub(r"\b[xX]{2,}\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def top_words(texts, how_many):
    """
    Returns the words with the highest average TF-IDF over the texts, and
    their scores.
    """
    vectorizer = TfidfVectorizer(stop_words="english", min_df=5)
    matrix = vectorizer.fit_transform(texts)
    scores = np.asarray(matrix.mean(axis=0)).ravel()
    order = np.argsort(scores)[::-1][:how_many]
    words = vectorizer.get_feature_names_out()
    return [words[i] for i in order], [scores[i] for i in order]


def plot_counts(counts):
    """
    Plot 1: bar chart of complaints per product (after merging).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Number of complaints with a narrative")
    ax.set_ylabel("")
    ax.set_title("Complaints per product")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_1_complaints_per_product.png"),
                dpi=150)
    plt.close(fig)


def plot_lengths(texts):
    """
    Plot 2: histogram of complaint length in words.
    """
    lengths = texts.str.split().str.len()
    cutoff = 600
    shown = lengths[lengths <= cutoff]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(shown, bins=40, color="steelblue")
    ax.axvline(lengths.median(), color="red", linestyle="--",
               label=f"median = {lengths.median():.0f} words")
    ax.set_xlabel("Words in complaint")
    ax.set_ylabel("Number of complaints")
    ax.set_title(f"Complaint length ({(lengths > cutoff).sum()} longer than "
                 f"{cutoff} words not shown)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_2_complaint_length.png"), dpi=150)
    plt.close(fig)


def plot_words_raw(texts):
    """
    Shows the most common words before cleaning. This is why I clean out
    the XXXX redactions.
    """
    words, scores = top_words(texts, 15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(words[::-1], scores[::-1], color="indianred")
    ax.set_xlabel("Average TF-IDF")
    ax.set_title("Top words BEFORE cleaning")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_3a_top_words_before_cleaning.png"),
                dpi=150)
    plt.close(fig)
    print("Top words before cleaning:", words[:8])


def plot_words_by_product(df):
    """
    Plot 3: top TF-IDF words for a few products (after cleaning).
    """
    vectorizer = TfidfVectorizer(stop_words="english", min_df=5)
    matrix = vectorizer.fit_transform(df[TEXT_COL])
    vocab = vectorizer.get_feature_names_out()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, product in zip(axes.ravel(), PRODUCTS_TO_SHOW):
        rows = (df[LABEL_COL] == product).to_numpy()
        if rows.sum() == 0:
            continue
        scores = np.asarray(matrix[rows].mean(axis=0)).ravel()
        order = np.argsort(scores)[::-1][:8]
        ax.barh([vocab[i] for i in order][::-1],
                [scores[i] for i in order][::-1], color="steelblue")
        ax.set_title(product)
        ax.set_xlabel("Average TF-IDF")
    fig.suptitle("Top words for a few products (after cleaning)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_3b_top_words_by_product.png"),
                dpi=150)
    plt.close(fig)


def main():
    """
    Loads, cleans, samples, splits and saves the data, then makes the plots.
    """
    ensure_dirs()

    df = load_raw(find_csv(DATA_PATH))
    print("Rows in the full file:", len(df))
    df = df.dropna(subset=[TEXT_COL])
    print("Rows with a narrative:", len(df))

    # Merge the renamed products and drop the ones I'm not using
    df[LABEL_COL] = df[LABEL_COL].map(MERGE)
    df = df.dropna(subset=[LABEL_COL])
    print("After merging products:", len(df), "complaints")
    counts = df[LABEL_COL].value_counts()
    print(counts)
    plot_counts(counts)

    # Random subsample so training runs in time
    df = df.sample(n=min(SUBSET_SIZE, len(df)), random_state=SEED)
    df = df.reset_index(drop=True)
    plot_lengths(df[TEXT_COL])
    plot_words_raw(df[TEXT_COL])

    # Cleaning decision from the plot above: remove the XXXX redactions
    df[TEXT_COL] = df[TEXT_COL].apply(clean_text)
    df = df[df[TEXT_COL].str.len() > 0]
    plot_words_by_product(df)

    # Split once: 70% train, 15% validation, 15% test, same mix of products
    train, rest = train_test_split(df, test_size=0.3, random_state=SEED,
                                   stratify=df[LABEL_COL])
    val, test = train_test_split(rest, test_size=0.5, random_state=SEED,
                                 stratify=rest[LABEL_COL])
    train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    val.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    test.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)
    print("\nSplit sizes (train / val / test):",
          len(train), len(val), len(test))

    table = pd.DataFrame({"train": train[LABEL_COL].value_counts(),
                          "val": val[LABEL_COL].value_counts(),
                          "test": test[LABEL_COL].value_counts()})
    table.to_csv(os.path.join(OUT_DIR, "split_counts.csv"))
    print(table)


main()
