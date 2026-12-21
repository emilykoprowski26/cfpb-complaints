"""
Name: Emily Koprowski
Purpose: Step 2 of my CSCI 357 final project. The baseline: TF-IDF word
counts into logistic regression (a first-half method). It trains on the
same split the network uses. I pick C using the validation set only; the
test predictions are saved and not looked at until 04_evaluate.py.
Resources: Lecture 9 (logistic regression), Lecture 16 (validation set),
Lecture 17 (logistic regression on features), scikit-learn docs for
TfidfVectorizer (TF-IDF isn't in the lectures) and LogisticRegression.
"""
import json
import os
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from common import LABEL_COL, OUT_DIR, TEXT_COL, ensure_dirs, load_splits

C_VALUES = [0.1, 1, 10]  # how strongly to regularize; I'll pick on validation


def main():
    """
    Trains the baseline, picks the best C on validation, saves predictions.
    """
    ensure_dirs()
    train, val, test = load_splits()

    vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
    x_train = vectorizer.fit_transform(train[TEXT_COL])
    x_val = vectorizer.transform(val[TEXT_COL])
    x_test = vectorizer.transform(test[TEXT_COL])

    best_acc = -1
    best_model = None
    best_c = None
    best_seconds = None
    for c_value in C_VALUES:
        start = time.time()
        model = LogisticRegression(C=c_value, max_iter=1000)
        model.fit(x_train, train[LABEL_COL])
        seconds = time.time() - start
        acc = accuracy_score(val[LABEL_COL], model.predict(x_val))
        print(f"C = {c_value}: validation accuracy {acc:.3f} "
              f"(trained in {seconds:.0f} s)")
        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_c = c_value
            best_seconds = seconds
    print(f"Best C on validation: {best_c} (accuracy {best_acc:.3f})")

    # Save predictions for validation and test (test isn't scored here)
    val_part = pd.DataFrame({"split": "val", "true": val[LABEL_COL],
                             "pred": best_model.predict(x_val)})
    test_part = pd.DataFrame({"split": "test", "true": test[LABEL_COL],
                              "pred": best_model.predict(x_test)})
    preds = pd.concat([val_part, test_part])
    preds.to_csv(os.path.join(OUT_DIR, "preds_baseline.csv"), index=False)

    info = {"model": "TF-IDF + logistic regression", "best_C": best_c,
            "val_accuracy": best_acc, "train_seconds": best_seconds}
    with open(os.path.join(OUT_DIR, "metrics_baseline.json"), "w",
              encoding="utf-8") as file:
        json.dump(info, file, indent=2)


main()
