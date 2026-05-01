# my_llm_project/training/scripts/train_model.py
"""
CPU-optimized medium model training script (Windows-safe).

Key protections:
 - num_workers=0 on Windows (avoids DataLoader multiprocessing pickling errors).
 - Top-level collate function (no lambdas / nested fns that can't be pickled).
 - Robust dataset loading with JSON decode handling.
 - Checkpoint save/load and resume.
 - Clear errors/messages for missing files.
"""

import os
import json
import math
import glob
import time
from pathlib import Path
from typing import List
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from transformers import RobertaTokenizerFast
from tqdm import tqdm

# -----------------------
# CONFIG (tweak if needed)
# -----------------------
BASE_DIR = Path(__file__).resolve().parents[3]  # my_llm_project
TOKENIZER_DIR = str(BASE_DIR / "model" / "tokenizer")
DATA_PATH = r"C:\projects\New folder\external_apis_list\clean_text_data.jsonl"  # adjust if needed
MODEL_DIR = str(BASE_DIR / "model" / "weights")
CHECKPOINT_PREFIX = "model_epoch"
MAX_LEN = 256               # token sequence length (shorter -> faster)
EMBED_DIM = 192             # medium model
NUM_LAYERS = 3
NUM_HEADS = 3
FF_DIM = 768
BATCH_SIZE = 16             # on CPU, moderate batch
GRAD_ACCUM_STEPS = 2        # accumulate grads -> effective batch = BATCH_SIZE * GRAD_ACCUM_STEPS
EPOCHS = 3
LR = 5e-4
NUM_WORKERS_DEFAULT = 0     # 0 on Windows to avoid pickling issues; can be higher on Linux
SAVE_EACH_EPOCH = True
SEED = 42

# -----------------------
# DEVICE & utils
# -----------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def makedirs(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -----------------------
# DATASET
# -----------------------
class JsonlTextDataset(Dataset):
    def __init__(self, path: str):
        self.samples: List[str] = []
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                try:
                    obj = json.loads(line)
                    # accept "text" or "html" fields
                    text = obj.get("text") or obj.get("html") or ""
                    text = text.strip()
                    if text:
                        self.samples.append(text)
                except json.JSONDecodeError:
                    # skip bad line but print occasionally for debug
                    if lineno % 200 == 0:
                        print(f"Warning: skipping invalid JSON at line {lineno}")
                    continue
        if len(self.samples) == 0:
            raise ValueError("No valid samples found in dataset.")
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]

# collate function must be top-level (picklable if workers >0)
def collate_batch(batch_texts: List[str], tokenizer: RobertaTokenizerFast, max_len: int = MAX_LEN):
    enc = tokenizer(batch_texts,
                    padding='longest',
                    truncation=True,
                    max_length=max_len,
                    return_tensors='pt')
    input_ids = enc['input_ids']            # (B, T)
    attention_mask = enc['attention_mask']  # (B, T)
    labels = input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return input_ids, attention_mask, labels

# -----------------------
# MODEL
# -----------------------
class MiniTransformerLM(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS, ff_dim=FF_DIM, max_len=MAX_LEN, pad_token_id=0):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_len, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self._reset_parameters()
    def _reset_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
    def forward(self, input_ids, attention_mask=None):
        b, t = input_ids.size()
        positions = torch.arange(0, t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        # encoder expects (B, T, C) with batch_first=True
        src_key_padding_mask = None
        if attention_mask is not None:
            src_key_padding_mask = attention_mask.eq(0)  # True where padding
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

# -----------------------
# TRAIN LOOP (top-level function)
# -----------------------
def train():
    set_seed()
    makedirs(MODEL_DIR)
    print(f"Device: {DEVICE}")
    print("Loading tokenizer...")
    if not os.path.isdir(TOKENIZER_DIR):
        raise FileNotFoundError(f"Tokenizer directory not found: {TOKENIZER_DIR}")
    tokenizer = RobertaTokenizerFast.from_pretrained(TOKENIZER_DIR, max_len=MAX_LEN)
    print("Tokenizer vocab size:", tokenizer.vocab_size)

    print("Loading dataset...")
    dataset = JsonlTextDataset(DATA_PATH)
    print(f"Found {len(dataset)} text samples.")

    # choose num_workers safely
    if os.name == "nt":
        num_workers = NUM_WORKERS_DEFAULT  # windows -> 0
    else:
        # allow modest parallelism on unix
        num_workers = min(2, os.cpu_count() or 0)

    print(f"Creating dataloader (batch={BATCH_SIZE}, workers={num_workers})...")
    # pass a callable collate with tokenizer bound via lambda would be unpicklable on some platforms;
    # use a small wrapper object here (we will use closure only in main thread if num_workers==0).
    def collate_fn_texts(batch):
        return collate_batch(batch, tokenizer, MAX_LEN)

    dataloader = DataLoader(dataset,
                            batch_size=BATCH_SIZE,
                            shuffle=True,
                            num_workers=num_workers,
                            collate_fn=collate_fn_texts,
                            pin_memory=False)

    print("Building model...")
    model = MiniTransformerLM(vocab_size=tokenizer.vocab_size,
                              embed_dim=EMBED_DIM,
                              num_heads=NUM_HEADS,
                              num_layers=NUM_LAYERS,
                              ff_dim=FF_DIM,
                              max_len=MAX_LEN,
                              pad_token_id=tokenizer.pad_token_id)
    model.to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    global_step = 0

    # resume checkpoint if present
    ckpt_paths = sorted(Path(MODEL_DIR).glob(f"{CHECKPOINT_PREFIX}_epoch*.pt"))
    start_epoch = 0
    if ckpt_paths:
        latest = str(ckpt_paths[-1])
        print(f"Loading checkpoint {latest}")
        state = torch.load(latest, map_location=DEVICE)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state.get("optimizer", optimizer.state_dict()))
        global_step = state.get("step", 0)
        start_epoch = state.get("epoch", 0)
        print(f"Resumed from epoch {start_epoch} (step {global_step})")

    model.train()
    for epoch in range(start_epoch, EPOCHS):
        epoch_loss = 0.0
        batch_count = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}", unit="batch")
        optimizer.zero_grad()
        for step, batch in enumerate(pbar):
            try:
                input_ids, attention_mask, labels = batch
            except Exception as e:
                print("Error in collating batch:", e)
                continue

            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(input_ids, attention_mask=attention_mask)  # (B, T, V)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss = loss / GRAD_ACCUM_STEPS
            loss.backward()
            epoch_loss += (loss.item() * GRAD_ACCUM_STEPS)
            batch_count += 1

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            pbar.set_postfix({"loss": f"{loss.item()*GRAD_ACCUM_STEPS:.4f}"})

        avg_loss = epoch_loss / (batch_count if batch_count > 0 else 1)
        print(f"Epoch {epoch+1} finished. Avg loss: {avg_loss:.4f}")

        # save checkpoint at epoch end
        if SAVE_EACH_EPOCH:
            ckpt_path = os.path.join(MODEL_DIR, f"{CHECKPOINT_PREFIX}_epoch{epoch+1}.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": global_step, "epoch": epoch+1}, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

    # final save
    final_path = os.path.join(MODEL_DIR, f"{CHECKPOINT_PREFIX}_final.pt")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": global_step, "epoch": EPOCHS}, final_path)
    print("Training complete. Final model saved to:", final_path)


if __name__ == "__main__":
    try:
        train()
    except Exception as exc:
        print("Fatal error during training:", exc)
        raise
