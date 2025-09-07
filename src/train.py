import datetime
import os
import platform

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert/distilbert-base-uncased"
DATASET_NAME = "dair-ai/emotion"
WANDB_RUN_NAME = "distilbert-emotion"
OUTPUT_DIR = "./runs/emotion-distilbert"

# ================================
# Repro and device selection
# ================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

device = (
    torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
)
print("Using device:", device)

# ================================
# Dataset
# ================================
ds = load_dataset(DATASET_NAME)
labels = ds["train"].features["label"].names
num_labels = len(labels)

print("Labels:", labels)
print("Number of labels:", num_labels)

# ================================
# Tokenizer
# ================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def preprocess(ex: dict) -> dict:
    """Preprocess the data"""
    return tokenizer(ex["text"], truncation=True)


encoded = ds.map(preprocess, batched=True, remove_columns=["text"])
collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ================================
# Metrics
# ================================
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")


def compute_metrics(eval_pred: tuple) -> dict:
    """Compute the metrics"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1.compute(predictions=preds, references=labels, average="macro")["f1"],
    }


# ================================
# Training
# ================================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=num_labels
).to(device)

train_args = TrainingArguments(
    output_dir="runs/emotion-distilbert",
    eval_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.06,
    logging_steps=50,
    dataloader_num_workers=0,
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1",
    greater_is_better=True,
    report_to=["wandb"],
    run_name=f"{WANDB_RUN_NAME}-{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}",
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=encoded["train"],
    eval_dataset=encoded["validation"],
    processing_class=tokenizer,
    data_collator=collator,
    compute_metrics=compute_metrics,
)

print("Training...")
train_result = trainer.train()
print("Training complete!")

print("Evaluating...")
val_metrics = trainer.evaluate()
print("Validation metrics:", val_metrics)
test_metrics = trainer.evaluate(encoded["test"])
print("Test metrics:", test_metrics)
print("Evaluation complete!")

print("Saving model...")
trainer.save_model(os.path.join(OUTPUT_DIR, "best"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "best"))
print("Model saved!")

print("Done!")
