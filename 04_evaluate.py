"""
Name: Emily Koprowski
Purpose: Step 4 of my CSCI 357 final project. Scores the baseline and the
network on the TEST set (used once, at the end), makes the comparison table,
the confusion matrices and the error analysis for the report.
Resources: Lecture 9 (confusion matrix), Lecture 16 (loss curves, test set),
scikit-learn docs for precision_score and recall_score (precision and
recall aren't in the lectures; the project page asks for them).
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

from common import (FIG_DIR, LABEL_COL, OUT_DIR, SEED, TEXT_COL, ensure_dirs,
                    get_scores, plot_confusion)

LINES = []


# Which network run to score on the test set (the one with the best
# validation score).
RUN_TAG = "run1"

def say(line=""):
    """
    Prints a line and also remembers it, so it can be saved to a file.
    """
    print(line)
    LINES.append(str(line))


def read_json(name):
    """
    Reads a metrics file from the outputs folder.
    """
    with open(os.path.join(OUT_DIR, name), encoding="utf-8") as file:
        return json.load(file)


def plot_recall_by_product(classes, base_recall, net_recall, net_name):
    """
    Grouped bar chart: recall for each product, baseline vs network.
    """
    positions = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(positions - 0.2, base_recall, height=0.4, label="Baseline")
    ax.barh(positions + 0.2, net_recall, height=0.4, label=net_name)
    ax.set_yticks(positions)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Recall on the test set")
    ax.set_xlim(0, 1)
    ax.set_title("Recall by product")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "recall_by_product.png"), dpi=150)
    plt.close(fig)


def top_confusions(true, pred, how_many):
    """
    Returns the most common mistakes as (true product, predicted product,
    count).
    """
    wrong = pd.DataFrame({"true": true, "pred": pred})
    wrong = wrong[wrong["true"] != wrong["pred"]]
    pairs = wrong.groupby(["true", "pred"]).size()
    pairs = pairs.sort_values(ascending=False).head(how_many)
    return [(t, p, n) for (t, p), n in pairs.items()]


def main():
    """
    Builds every result table and figure from the saved predictions.
    """
    ensure_dirs()

    base = pd.read_csv(os.path.join(OUT_DIR, "preds_baseline.csv"))
    net = pd.read_csv(os.path.join(OUT_DIR, f"preds_network_{RUN_TAG}.csv"))
    base_test = base[base["split"] == "test"].reset_index(drop=True)
    net_test = net[net["split"] == "test"].reset_index(drop=True)
    test = pd.read_csv(os.path.join(OUT_DIR, "test.csv"))
    if not (base_test["true"].equals(net_test["true"])
            and len(test) == len(base_test)):
        raise ValueError("The two models weren't scored on the same test "
                         "rows. Rerun 02 and 03 after 01.")
    classes = sorted(base_test["true"].unique())
    base_info = read_json("metrics_baseline.json")
    net_info = read_json(f"metrics_network_{RUN_TAG}.json")

    # Comparison table (test set)
    rows = []
    for name, part, info in [("Baseline: TF-IDF + logistic regression",
                              base_test, base_info),
                             ("Network: DistilBERT fine-tuned", net_test,
                              net_info)]:
        acc, prec, rec = get_scores(part["true"], part["pred"])
        rows.append({"model": name, "test accuracy": round(acc, 4),
                     "macro precision": round(prec, 4),
                     "macro recall": round(rec, 4),
                     "validation accuracy": round(info["val_accuracy"], 4),
                     "training time (s)": round(info["train_seconds"])})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "comparison_table.csv"), index=False)
    say("TEST-SET COMPARISON")
    say(table.to_string(index=False))
    say(f"\nNetwork parameters: {net_info['parameters']:,} | device: "
        f"{net_info['device']} | best epoch: {net_info['best_epoch']} of "
        f"{net_info['epochs_run']}")

    # Per-product precision and recall
    per_class = pd.DataFrame({"product": classes})
    base_recall = recall_score(base_test["true"], base_test["pred"],
                               labels=classes, average=None, zero_division=0)
    net_recall = recall_score(net_test["true"], net_test["pred"],
                              labels=classes, average=None, zero_division=0)
    per_class["baseline precision"] = precision_score(
        base_test["true"], base_test["pred"], labels=classes, average=None,
        zero_division=0)
    per_class["baseline recall"] = base_recall
    per_class["network precision"] = precision_score(
        net_test["true"], net_test["pred"], labels=classes, average=None,
        zero_division=0)
    per_class["network recall"] = net_recall
    per_class = per_class.round(3)
    per_class.to_csv(os.path.join(OUT_DIR, "per_product_scores.csv"),
                     index=False)
    say("\nPER-PRODUCT SCORES (test)")
    say(per_class.to_string(index=False))

    # Figures
    plot_confusion(base_test["true"], base_test["pred"], classes,
                   "Baseline confusion matrix (test)",
                   os.path.join(FIG_DIR, "confusion_baseline.png"))
    plot_confusion(net_test["true"], net_test["pred"], classes,
                   "DistilBERT confusion matrix (test)",
                   os.path.join(FIG_DIR, "confusion_network.png"))
    plot_recall_by_product(classes, base_recall, net_recall, "DistilBERT")

    # Error analysis
    base_right = (base_test["true"] == base_test["pred"]).to_numpy()
    net_right = (net_test["true"] == net_test["pred"]).to_numpy()
    say("\nWHO FIXES WHOSE MISTAKES (test)")
    both_right = (base_right & net_right).sum()
    only_net = (~base_right & net_right).sum()
    only_base = (base_right & ~net_right).sum()
    both_wrong = (~base_right & ~net_right).sum()
    say(f"Both right:                    {both_right}")
    say(f"Network right, baseline wrong: {only_net}")
    say(f"Baseline right, network wrong: {only_base}")
    say(f"Both wrong:                    {both_wrong}")

    for name, part in [("Baseline", base_test), ("Network", net_test)]:
        say(f"\n{name}: most common mistakes (true -> predicted)")
        for true, pred, count in top_confusions(part["true"], part["pred"], 6):
            say(f"  {true} -> {pred}: {count}")

    # A few mistakes to read. Check these for personal info before sharing.
    examples = test.copy()
    examples["baseline_pred"] = base_test["pred"]
    examples["network_pred"] = net_test["pred"]
    examples = examples[~net_right].sample(
        n=min(15, int((~net_right).sum())), random_state=SEED)
    examples[TEXT_COL] = examples[TEXT_COL].str.slice(0, 300)
    examples = examples.rename(columns={LABEL_COL: "true_product"})
    examples.to_csv(os.path.join(OUT_DIR, "network_error_examples.csv"),
                    index=False)
    say("\nSaved 15 network mistakes to outputs/network_error_examples.csv")

    with open(os.path.join(OUT_DIR, "results_summary.txt"), "w",
              encoding="utf-8") as file:
        file.write("\n".join(LINES))


main()
