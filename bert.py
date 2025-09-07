import os
import random
import numpy as np
import pandas as pd
from typing import Dict

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import torch
from torch import nn
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# --------------- CONFIG ---------------
CSV_PATH  = r"D:\Final year Project\ML Training\whatuni_reviews_20250902_032816.csv"
TEXT_COL  = "Review"
LABEL_COL = "Label"

MODEL_NAME = "bert-base-uncased"   # try "roberta-base" later
OUTPUT_DIR = r".\bert_results"

MAX_LEN      = 192
TRAIN_EPOCHS = 3
TRAIN_BATCH  = 16
EVAL_BATCH   = 16
LR           = 2e-5
WEIGHT_DECAY = 0.01
SEED         = 42
USE_FP16     = False               # keep False on CPU
SAVE_TOTAL_LIMIT = 2

# --------------- UTILS ---------------
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def arg_supported(cls, arg_name: str) -> bool:
    return arg_name in TrainingArguments.__init__.__code__.co_varnames

# --------------- DATA ---------------
print("Loading dataset from:", CSV_PATH)
df = pd.read_csv(CSV_PATH)[[TEXT_COL, LABEL_COL]].dropna().drop_duplicates(subset=[TEXT_COL])
df[LABEL_COL] = df[LABEL_COL].astype(int)

bad = set(df[LABEL_COL].unique()) - {0,1,2}
if bad:
    raise ValueError(f"Unexpected labels: {bad}. Expected only {{0,1,2}}.")

print("Label distribution:", df[LABEL_COL].value_counts().to_dict())

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df[TEXT_COL].tolist(),
    df[LABEL_COL].tolist(),
    test_size=0.2,
    stratify=df[LABEL_COL],
    random_state=SEED
)

classes = np.array([0,1,2])
class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_labels)
class_weights = torch.tensor(class_weights, dtype=torch.float)
print("Class weights (0,1,2):", class_weights.tolist())

# --------------- TOKENIZER / DATASET ---------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

class ReviewsDS(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts, self.labels = texts, labels
        self.tokenizer, self.max_len = tokenizer, max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_ds = ReviewsDS(train_texts, train_labels, tokenizer, MAX_LEN)
test_ds  = ReviewsDS(test_texts,  test_labels,  tokenizer, MAX_LEN)

# --------------- MODEL ---------------
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

# Weighted CE loss Trainer — accept **kwargs to be version-safe
class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor = None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits
        if self.class_weights is not None and self.class_weights.device != logits.device:
            self.class_weights = self.class_weights.to(logits.device)
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights) if self.class_weights is not None else nn.CrossEntropyLoss()
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

# --------------- TRAINING ARGS (version-safe) ---------------
set_seed()

ta_kwargs = {
    "output_dir": OUTPUT_DIR,
    "per_device_train_batch_size": TRAIN_BATCH,
    "per_device_eval_batch_size": EVAL_BATCH,
    "num_train_epochs": TRAIN_EPOCHS,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "logging_steps": 50,
    "save_total_limit": SAVE_TOTAL_LIMIT,
    "seed": SEED,
    "dataloader_pin_memory": False,   # silence CPU warning
}

if arg_supported(TrainingArguments, "fp16"):
    ta_kwargs["fp16"] = USE_FP16

if arg_supported(TrainingArguments, "evaluation_strategy"):
    ta_kwargs.update({
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch" if arg_supported(TrainingArguments, "save_strategy") else "no",
    })
    if arg_supported(TrainingArguments, "load_best_model_at_end"):
        ta_kwargs["load_best_model_at_end"] = True
    if arg_supported(TrainingArguments, "metric_for_best_model"):
        ta_kwargs["metric_for_best_model"] = "f1_macro"
    if arg_supported(TrainingArguments, "greater_is_better"):
        ta_kwargs["greater_is_better"] = True
    if arg_supported(TrainingArguments, "report_to"):
        ta_kwargs["report_to"] = "none"
else:
    if arg_supported(TrainingArguments, "save_steps"):
        ta_kwargs["save_steps"] = 500

args = TrainingArguments(**ta_kwargs)

# --------------- TRAIN / EVAL ---------------
trainer = WeightedTrainer(
    class_weights=class_weights,
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,  # deprecation warning is fine
    compute_metrics=compute_metrics,
)

train_result = trainer.train()
print("Training complete.")

eval_result = trainer.evaluate()
print("Eval metrics:", eval_result)

pred = trainer.predict(test_ds).predictions
y_pred = pred.argmax(axis=-1)

print("\nClassification Report:\n", classification_report(test_labels, y_pred, digits=3))
print("\nConfusion Matrix:\n", confusion_matrix(test_labels, y_pred))

# --------------- SAVE ---------------
save_dir = os.path.join(OUTPUT_DIR, "best_model")
os.makedirs(save_dir, exist_ok=True)
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
print("Saved model and tokenizer to:", save_dir)
