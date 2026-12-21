"""
Name: Emily Koprowski
Purpose: Step 3 of my CSCI 357 final project. Fine-tunes DistilBERT (a
pretrained transformer from Hugging Face) in PyTorch to predict the product
of a complaint. Uses the same train/validation/test split as the baseline.
Regularization: dropout (built into DistilBERT), weight decay, and early
stopping on the validation loss. Run it on a GPU (Kaggle Notebook).
Resources: Lecture 12 and 13 (PyTorch training loop), Lecture 15
(Hugging Face and transformers), Lecture 16 (validation set, loss curves,
weight decay, early stopping), Lecture 17 (transfer learning), Hugging Face
docs for AutoTokenizer and AutoModelForSequenceClassification.
"""
import copy
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (FIG_DIR, LABEL_COL, OUT_DIR, SEED, TEXT_COL, ensure_dirs,
                    load_splits)

# Settings. Change these, then run the file again. For my two runs:
# run1 used LEARNING_RATE = 2e-5, run2 used LEARNING_RATE = 1e-5.
RUN_TAG = "run1"          # name for this run (used in the output file names)
LEARNING_RATE = 2e-5
EPOCHS = 4
MAX_LEN = 256             # complaints are cut off after this many tokens
BATCH_SIZE = 32
WEIGHT_DECAY = 0.01
PATIENCE = 2              # stop after this many epochs with no improvement
SUBSET = 0                # set to 200 for a quick test of the code

MODEL_NAME = "distilbert-base-uncased"


def make_loader(df, tokenizer, label_to_id, max_len, batch_size, shuffle):
    """
    Turns a dataframe of complaints into a DataLoader of batches. Each
    complaint is cut or padded to max_len tokens.
    """
    encoded = tokenizer(list(df[TEXT_COL]), truncation=True,
                        padding="max_length", max_length=max_len,
                        return_tensors="pt")
    labels = torch.tensor([label_to_id[p] for p in df[LABEL_COL]])
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"],
                            labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_step(model, loader, loss_fn, optimizer, scaler, device):
    """
    One epoch of training. Returns the average loss per batch.
    """
    model.train()
    use_amp = device == "cuda"
    total_loss = 0
    for input_ids, mask, labels in loader:
        input_ids = input_ids.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        # 1. Forward pass (half precision on the GPU to go faster)
        with torch.autocast(device_type=device, dtype=torch.float16,
                            enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=mask).logits
            loss = loss_fn(logits, labels)
        # 2. Zero grad, backward, step
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


def test_step(model, loader, loss_fn, device):
    """
    Runs the model on a validation or test loader without training.
    Returns the average loss, the accuracy, and the predicted label ids.
    """
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.inference_mode():
        for input_ids, mask, labels in loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            logits = model(input_ids=input_ids, attention_mask=mask).logits
            total_loss += loss_fn(logits, labels).item()
            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())
    preds = torch.cat(all_preds).numpy()
    true = torch.cat(all_labels).numpy()
    return total_loss / len(loader), float((preds == true).mean()), preds


def plot_history(history, tag):
    """
    Saves the training and validation loss curves.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history["train_loss"], marker="o",
            label="Train loss")
    ax.plot(history["epoch"], history["val_loss"], marker="o",
            label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"DistilBERT loss curves ({tag})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"loss_curves_{tag}.png"), dpi=150)
    plt.close(fig)


def main():
    """
    Fine-tunes DistilBERT, keeps the best epoch by validation loss, then
    saves predictions, loss curves and a metrics file.
    """

    ensure_dirs()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.manual_seed_all(SEED)
    else:
        print("No GPU found. Training will be very slow; set SUBSET = 200 "
              "just to test that the code runs.")

    train, val, test = load_splits()
    if SUBSET > 0:
        train = train.head(SUBSET)
        val = val.head(max(SUBSET // 3, 50))
        test = test.head(max(SUBSET // 3, 50))

    classes = sorted(pd.read_csv(os.path.join(OUT_DIR, "train.csv"))
                     [LABEL_COL].unique())
    label_to_id = {name: i for i, name in enumerate(classes)}
    print("Classes:", classes)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(train, tokenizer, label_to_id, MAX_LEN,
                               BATCH_SIZE, True)
    val_loader = make_loader(val, tokenizer, label_to_id, MAX_LEN,
                             BATCH_SIZE, False)
    test_loader = make_loader(test, tokenizer, label_to_id, MAX_LEN,
                              BATCH_SIZE, False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    loss_fn = nn.CrossEntropyLoss()
    # AdamW is Adam with weight decay built in (Lecture 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_step(model, train_loader, loss_fn, optimizer,
                                scaler, device)
        val_loss, val_acc, _ = test_step(model, val_loader, loss_fn, device)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch}: train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val accuracy {val_acc:.4f}")

        # Early stopping: keep the best epoch, stop if it stops improving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs = bad_epochs + 1
            if bad_epochs >= PATIENCE:
                print("Validation loss stopped improving. Stopping early.")
                break
    train_seconds = time.time() - start

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT_DIR, f"network_{RUN_TAG}.pt"))
    _, val_acc, val_ids = test_step(model, val_loader, loss_fn, device)
    _, _, test_ids = test_step(model, test_loader, loss_fn, device)
    print(f"Best epoch: {best_epoch} (validation accuracy {val_acc:.4f})")
    print("(Test predictions are saved but I'm not scoring them here.)")

    val_part = pd.DataFrame({"split": "val", "true": val[LABEL_COL].values,
                             "pred": [classes[i] for i in val_ids]})
    test_part = pd.DataFrame({"split": "test", "true": test[LABEL_COL].values,
                              "pred": [classes[i] for i in test_ids]})
    preds = pd.concat([val_part, test_part])
    preds.to_csv(os.path.join(OUT_DIR, f"preds_network_{RUN_TAG}.csv"),
                 index=False)
    pd.DataFrame(history).to_csv(
        os.path.join(OUT_DIR, f"history_{RUN_TAG}.csv"), index=False)
    plot_history(history, RUN_TAG)

    info = {"model": MODEL_NAME, "tag": RUN_TAG, "lr": LEARNING_RATE,
            "epochs_run": len(history["epoch"]), "best_epoch": best_epoch,
            "max_len": MAX_LEN, "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY, "val_accuracy": val_acc,
            "train_seconds": train_seconds, "parameters": n_params,
            "device": device}
    with open(os.path.join(OUT_DIR, f"metrics_network_{RUN_TAG}.json"),
              "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2)


main()
