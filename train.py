"""Fine-tune RuBERT on a CSV with Comment and Category columns."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

CHECKPOINT = "DeepPavlov/rubert-base-cased"
LABELS = ("Hatespeech", "Humour", "Impoliteness", "Regular", "Sarcasm")
LABEL_TO_ID = {name: index for index, name in enumerate(LABELS)}
SEED = 42


def load_splits(path):
    data = pd.read_csv(path, usecols=["Comment", "Category"], encoding="utf-8-sig")
    if data.isna().any().any() or data["Comment"].str.strip().eq("").any():
        raise ValueError("Comment and Category must contain non-empty values.")
    if set(data["Category"]) != set(LABELS):
        raise ValueError(f"Category must contain all five labels: {', '.join(LABELS)}.")
    texts = data["Comment"].tolist()
    targets = data["Category"].map(LABEL_TO_ID).tolist()
    train_val_x, test_x, train_val_y, test_y = train_test_split(
        texts, targets, test_size=0.2, random_state=SEED, stratify=targets
    )
    train_x, val_x, train_y, val_y = train_test_split(
        train_val_x, train_val_y, test_size=0.2, random_state=SEED, stratify=train_val_y
    )
    splits = {"train": (train_x, train_y), "val": (val_x, val_y), "test": (test_x, test_y)}
    for name, (_, labels) in splits.items():
        if set(labels) != set(LABEL_TO_ID.values()):
            raise ValueError(f"The {name} split lacks a class. Add more samples per class.")
    return splits


def train(splits, output_dir, epochs, batch_size, max_length):
    import os
    import random

    os.environ["TF_USE_LEGACY_KERAS"] = "1"

    import numpy as np
    import tensorflow as tf
    from transformers import AutoTokenizer, TFBertForSequenceClassification

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)

    def make_dataset(texts, labels, shuffle=False):
        encoded = tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=max_length, return_tensors="tf",
        )
        targets = tf.convert_to_tensor(labels, dtype=tf.int32)
        dataset = tf.data.Dataset.from_tensor_slices((dict(encoded), targets))
        if shuffle:
            dataset = dataset.shuffle(len(texts), seed=SEED)
        return dataset.batch(batch_size)

    train_set = make_dataset(*splits["train"], shuffle=True)
    val_set = make_dataset(*splits["val"])
    test_set = make_dataset(*splits["test"])
    model = TFBertForSequenceClassification.from_pretrained(
        CHECKPOINT,
        from_pt=True,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )
    model.fit(train_set, validation_data=val_set, epochs=epochs, callbacks=[early_stop])
    predictions = np.argmax(model.predict(test_set).logits, axis=-1)
    report = classification_report(
        splits["test"][1], predictions,
        labels=list(range(len(LABELS))), target_names=LABELS,
        output_dict=True, zero_division=0,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    model.save_pretrained(output_dir / "model")
    tokenizer.save_pretrained(output_dir / "model")
    print(f"Test macro-F1: {report['macro avg']['f1-score']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--check-data", action="store_true",
                        help="Validate and split the CSV without loading RuBERT.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length) < 1 or args.max_length > 512:
        parser.error("Use positive parameters and a maximum sequence length of 512.")
    try:
        splits = load_splits(args.data)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for name, (texts, _) in splits.items():
        print(f"{name}: {len(texts)}")
    if not args.check_data:
        train(splits, args.output, args.epochs, args.batch_size, args.max_length)


if __name__ == "__main__":
    main()
