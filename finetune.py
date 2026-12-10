#!/usr/bin/env python3
"""
Fine-tune candidate transformer models on YangYang-Research/web-attack-detection.

Loads the Hugging Face dataset, normalises the Sentence and Label columns into
non-overlapping training and held-out validation splits, fine-tunes each
candidate model in CANDIDATE_CONFIGS with per-epoch evaluation, saves the best
just-fit checkpoint and training history JSON, and prints a comparison summary.

Safety: classroom / research prototype -- not a production security control.
"""

import inspect
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


# Module-level constants
PATCH_VERSION = "Patch v1.0"
DATASET_ID = "YangYang-Research/web-attack-detection"
RANDOM_SEED = 42
TRAIN_SIZE = 10000  # Adjust based on available compute (e.g., 10,000 - 50,000)
VAL_SIZE = 2000
MAX_LENGTH = 256
OUTPUT_BASE_DIR = "./models"

LABEL_MAP: Dict[int, str] = {0: "Benign", 1: "Payload (Web Attack)"}
ID2LABEL: Dict[int, str] = {0: "BENIGN", 1: "PAYLOAD"}
LABEL2ID: Dict[str, int] = {"BENIGN": 0, "PAYLOAD": 1}

RAW_LABEL_MAP: Dict[str, int] = {
    "0": 0,
    "BENIGN": 0,
    "NORMAL": 0,
    "1": 1,
    "PAYLOAD": 1,
    "ATTACK": 1,
}

CANDIDATE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "distilbert": {
        "model_id": "distilbert/distilbert-base-uncased",
        "learning_rate": 3e-5,
        "batch_size": 32,
        "epochs": 4,
        "weight_decay": 0.01,
    },
    "roberta": {
        "model_id": "FacebookAI/roberta-base",
        "learning_rate": 2e-5,
        "batch_size": 32,
        "epochs": 4,
        "weight_decay": 0.01,
    },
}


def normalise_columns(ds: Dataset) -> Dataset:
    """
    Normalise dataset column names and label values for sequence classification.

    Maps 'Sentence' -> 'text' and 'Label'/'labels' -> 'label', drops empty or
    null rows, and ensures integer labels (0=Benign, 1=Payload).

    Parameters:
        ds (Dataset): Raw Hugging Face Dataset split.

    Returns:
        Dataset: Cleaned Dataset with 'text' (str) and 'label' (int) columns.
    """
    if "Sentence" in ds.column_names and "text" not in ds.column_names:
        ds = ds.rename_column("Sentence", "text")
    elif "sentence" in ds.column_names and "text" not in ds.column_names:
        ds = ds.rename_column("sentence", "text")

    if "Label" in ds.column_names and "label" not in ds.column_names:
        ds = ds.rename_column("Label", "label")
    elif "labels" in ds.column_names and "label" not in ds.column_names:
        ds = ds.rename_column("labels", "label")

    if "text" not in ds.column_names:
        raise ValueError(f"Expected a 'Sentence' or 'text' column; got {ds.column_names}")
    if "label" not in ds.column_names:
        raise ValueError(f"Expected a 'Label' or 'label' column; got {ds.column_names}")

    ds = ds.filter(
        lambda row: row["text"] is not None
        and str(row["text"]).strip() != ""
        and row["label"] is not None
    )

    def map_label(example: Dict[str, Any]) -> Dict[str, Any]:
        raw_val = example["label"]
        if isinstance(raw_val, (int, np.integer)):
            int_label = int(raw_val)
        else:
            key = str(raw_val).strip().upper()
            if key not in RAW_LABEL_MAP:
                raise ValueError(f"Unexpected label value: {raw_val!r}")
            int_label = RAW_LABEL_MAP[key]
        if int_label not in LABEL_MAP:
            raise ValueError(f"Label out of binary range (0/1): {int_label}")
        return {"text": str(example["text"]), "label": int_label}

    return ds.map(map_label)


def take_slice(ds: Dataset, n: Optional[int], seed: int = RANDOM_SEED) -> Dataset:
    """
    Deterministically shuffle a dataset and take up to n rows.

    Parameters:
        ds (Dataset): Input Hugging Face Dataset.
        n (Optional[int]): Maximum number of rows to select, or None for all rows.
        seed (int): Random seed for reproducible shuffling.

    Returns:
        Dataset: Shuffled subset containing at most n rows.
    """
    ds = ds.shuffle(seed=seed)
    if n is not None and n < len(ds):
        return ds.select(range(n))
    return ds


def prepare_splits(
    dataset_id: str = DATASET_ID,
    max_train_rows: int = TRAIN_SIZE,
    max_val_rows: int = VAL_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[Dataset, Dataset, str]:
    """
    Load the Hub dataset and create strictly non-overlapping train/val splits.

    Parameters:
        dataset_id (str): Hugging Face Hub dataset identifier.
        max_train_rows (int): Number of training rows to select.
        max_val_rows (int): Number of held-out validation rows to select.
        seed (int): Random seed used when shuffling single-split datasets.

    Returns:
        Tuple[Dataset, Dataset, str]: (train_raw, val_raw, val_source_description).
    """
    bundle = load_dataset(dataset_id)
    if hasattr(bundle, "column_names") and not hasattr(bundle, "keys"):
        data = normalise_columns(bundle).shuffle(seed=seed)
        train_end = min(max_train_rows, len(data))
        val_end = min(train_end + max_val_rows, len(data))
        if train_end >= len(data):
            raise ValueError("Not enough rows to create a held-out validation split.")
        train_raw = data.select(range(0, train_end))
        val_raw = data.select(range(train_end, val_end))
        val_source = f"held-out indices {train_end}:{val_end} (seed={seed})"
    elif "validation" in bundle:
        train_raw = take_slice(normalise_columns(bundle["train"]), max_train_rows, seed=seed)
        val_raw = take_slice(normalise_columns(bundle["validation"]), max_val_rows, seed=seed)
        val_source = "official validation split"
    elif "test" in bundle:
        train_raw = take_slice(normalise_columns(bundle["train"]), max_train_rows, seed=seed)
        val_raw = take_slice(normalise_columns(bundle["test"]), max_val_rows, seed=seed)
        val_source = "official test split (held out from training)"
    else:
        data = normalise_columns(bundle["train"]).shuffle(seed=seed)
        train_end = min(max_train_rows, len(data))
        val_end = min(train_end + max_val_rows, len(data))
        if train_end >= len(data):
            raise ValueError("Not enough train rows to make a held-out validation split.")
        train_raw = data.select(range(0, train_end))
        val_raw = data.select(range(train_end, val_end))
        val_source = f"held-out train indices {train_end}:{val_end} (seed={seed})"

    return train_raw, val_raw, val_source


class PrintEpochValCallback(TrainerCallback):
    """Trainer callback that prints aligned validation metrics after each epoch."""

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: Any,
        control: Any,
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Print validation loss and percentage accuracy at the end of an epoch.

        Parameters:
            args (TrainingArguments): Active training arguments.
            state (Any): Trainer state containing the current epoch number.
            control (Any): Trainer control flags.
            metrics (Optional[Dict[str, Any]]): Evaluation metrics dictionary.

        Returns:
            None
        """
        if not metrics or "eval_loss" not in metrics:
            return
        acc = metrics.get("eval_accuracy")
        acc_s = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "n/a"
        epoch_s = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(
            f"Epoch {epoch_s:<2} | val_loss={metrics['eval_loss']:.4f} | val_acc={acc_s}"
        )


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    """
    Compute classification accuracy from model logits and ground-truth labels.

    Parameters:
        eval_pred (Tuple[np.ndarray, np.ndarray]): Tuple of (logits, labels).

    Returns:
        Dict[str, float]: Dictionary containing the 'accuracy' metric.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = float((preds == labels).mean())
    return {"accuracy": accuracy}


def training_arguments(output_dir: str, config: Dict[str, Any]) -> TrainingArguments:
    """
    Build TrainingArguments configured for per-epoch evaluation and best-model saving.

    Parameters:
        output_dir (str): Directory where checkpoints and logs will be saved.
        config (Dict[str, Any]): Candidate hyperparameter dictionary.

    Returns:
        TrainingArguments: Configured Hugging Face TrainingArguments instance.
    """
    use_cpu = not torch.cuda.is_available()
    kwargs: Dict[str, Any] = dict(
        output_dir=output_dir,
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        learning_rate=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_accuracy",
        greater_is_better=True,
        save_total_limit=1,
        report_to="none",
        seed=RANDOM_SEED,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    if "use_cpu" in params:
        kwargs["use_cpu"] = use_cpu
    elif "no_cuda" in params:
        kwargs["no_cuda"] = use_cpu

    return TrainingArguments(**kwargs)


def extract_epoch_history(log_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Aggregate per-epoch training loss and validation metrics from Trainer logs.

    Parameters:
        log_history (List[Dict[str, Any]]): Trainer state log_history entries.

    Returns:
        List[Dict[str, Any]]: Sorted list of per-epoch metric dictionaries.
    """
    by_epoch: Dict[int, Dict[str, Any]] = {}
    for row in log_history:
        if "epoch" not in row:
            continue
        ep = int(round(float(row["epoch"])))
        entry = by_epoch.setdefault(ep, {"epoch": ep})
        if "loss" in row:
            entry["train_loss"] = round(float(row["loss"]), 6)
        if "eval_loss" in row:
            entry["eval_loss"] = round(float(row["eval_loss"]), 6)
        if "eval_accuracy" in row:
            entry["eval_accuracy"] = round(float(row["eval_accuracy"]), 6)
    return [by_epoch[k] for k in sorted(by_epoch)]


def finetune(
    candidate_key: str,
    config: Dict[str, Any],
    train_raw: Dataset,
    val_raw: Dataset,
    val_source: str,
) -> Dict[str, Any]:
    """
    Fine-tune one candidate model, track overfitting per epoch, and save the best checkpoint.

    Parameters:
        candidate_key (str): Short identifier key from CANDIDATE_CONFIGS.
        config (Dict[str, Any]): Model ID and training hyperparameters.
        train_raw (Dataset): Normalised training split.
        val_raw (Dataset): Normalised held-out validation split.
        val_source (str): Human-readable description of the validation split origin.

    Returns:
        Dict[str, Any]: Run summary including hyperparameters, best epoch, and accuracy.
    """
    model_name = config["model_id"]
    output_dir = os.path.join(OUTPUT_BASE_DIR, candidate_key)
    best_model_dir = os.path.join(output_dir, "best_model")
    os.makedirs(output_dir, exist_ok=True)

    device_label = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    print(f"\n--- Candidate: {candidate_key} ({model_name}) on {device_label} ---")
    print(
        f"Settings: train_n={len(train_raw)}, val_n={len(val_raw)} ({val_source}), "
        f"epochs={config['epochs']}, lr={config['learning_rate']}, batch_size={config['batch_size']}"
    )

    # --- 1) Load tokenizer + classification head (2 labels) ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # --- 2) Tokenise train and held-out validation splits ---
    def tokenize(batch: Dict[str, List[str]]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    def prepare(ds: Dataset) -> Dataset:
        drop_cols = [c for c in ds.column_names if c not in ("label",)]
        return ds.map(tokenize, batched=True, remove_columns=drop_cols)

    train_ds = prepare(train_raw)
    val_ds = prepare(val_raw)

    # --- 3) TrainingArguments: evaluate and checkpoint after every epoch ---
    args = training_arguments(output_dir, config)

    # --- 4) Trainer wires model + data + args together ---
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[PrintEpochValCallback()],
    )

    # --- 5) Fine-tune (validation loss and accuracy print after each epoch) ---
    print("Starting trainer.train() ...")
    trainer.train()

    epoch_history = extract_epoch_history(trainer.state.log_history)
    print("\nPer-epoch training & validation summary:")
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Val Loss':<12} {'Val Acc':<10}")
    for row in epoch_history:
        tr_loss = f"{row['train_loss']:.4f}" if "train_loss" in row else "n/a"
        va_loss = f"{row['eval_loss']:.4f}" if "eval_loss" in row else "n/a"
        va_acc = f"{row['eval_accuracy'] * 100:.2f}%" if "eval_accuracy" in row else "n/a"
        print(f"{row['epoch']:<6} {tr_loss:<12} {va_loss:<12} {va_acc:<10}")

    eval_rows = [r for r in epoch_history if "eval_accuracy" in r]
    if not eval_rows:
        raise RuntimeError(f"No evaluation metrics recorded for {candidate_key}.")
    best_row = max(eval_rows, key=lambda r: (r["eval_accuracy"], -r["eval_loss"]))

    # --- 6) Save best Hugging Face-format folder (Hub-upload compatible) ---
    os.makedirs(best_model_dir, exist_ok=True)
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)
    model.config.save_pretrained(best_model_dir)

    summary: Dict[str, Any] = {
        "candidate": candidate_key,
        "model_id": model_name,
        "dataset_id": DATASET_ID,
        "random_seed": RANDOM_SEED,
        "train_n": len(train_raw),
        "val_n": len(val_raw),
        "val_source": val_source,
        "epochs": config["epochs"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "weight_decay": config.get("weight_decay", 0.01),
        "best_epoch": best_row["epoch"],
        "best_val_loss": best_row["eval_loss"],
        "best_val_accuracy": best_row["eval_accuracy"],
        "best_model_dir": best_model_dir,
        "history": epoch_history,
    }

    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Saved best checkpoint (Epoch {best_row['epoch']}) to: {best_model_dir}")
    print(f"Saved training history to: {history_path}")
    return summary


def main() -> None:
    """
    Entry point: run fine-tuning for all candidate models and report comparison results.

    Parameters:
        None

    Returns:
        None
    """
    print(f"ISOM5160 Homework 3 -- Web-Attack Detection Fine-Tuning ({PATCH_VERSION})")
    print("Safety: classroom / research prototype; not a production security control.\n")

    try:
        train_raw, val_raw, val_source = prepare_splits()
    except Exception as exc:
        print(f"ERROR: Failed to load or prepare dataset '{DATASET_ID}': {exc}")
        return

    print(f"Dataset: {DATASET_ID}")
    print(f"Training rows: {len(train_raw)} | Validation rows: {len(val_raw)} ({val_source})")
    print(f"Label mapping: {LABEL_MAP}")

    results: List[Dict[str, Any]] = []
    for candidate_key, config in CANDIDATE_CONFIGS.items():
        try:
            summary = finetune(candidate_key, config, train_raw, val_raw, val_source)
            results.append(summary)
        except Exception as exc:
            print(f"ERROR: Candidate '{candidate_key}' failed during fine-tuning: {exc}")

    if not results:
        print("\nNo candidate models completed successfully.")
        return

    print("\n=== Candidate Model Comparison Summary ===")
    print(
        f"{'Candidate':<12} {'Base Model':<34} {'Best Ep':<8} "
        f"{'Val Loss':<10} {'Val Acc':<10}"
    )
    for res in results:
        print(
            f"{res['candidate']:<12} {res['model_id']:<34} {res['best_epoch']:<8} "
            f"{res['best_val_loss']:<10.4f} {res['best_val_accuracy'] * 100:<9.2f}%"
        )

    winner = max(results, key=lambda r: (r["best_val_accuracy"], -r["best_val_loss"]))
    print(
        f"\nSelected Winner: {winner['candidate']} ({winner['model_id']}) "
        f"at Epoch {winner['best_epoch']} with Val Accuracy = {winner['best_val_accuracy'] * 100:.2f}%"
    )
    print(f"Best model folder ready for Hub upload: {winner['best_model_dir']}")

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    comparison_path = os.path.join(OUTPUT_BASE_DIR, "comparison_summary.json")
    with open(comparison_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Comparison summary written to: {comparison_path}")


if __name__ == "__main__":
    main()
