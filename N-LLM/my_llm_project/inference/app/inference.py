# my_llm_project/inference/app/inference.py
import os
import torch
import random
from pathlib import Path
from transformers import RobertaTokenizerFast
import torch.nn.functional as F
from training.scripts.train_model import MiniTransformerLM, MAX_LEN, EMBED_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM

# Paths
TOKENIZER_DIR = r"my_llm_project/model/tokenizer"
MODEL_DIR = r"my_llm_project/model/weights"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = 10
MAX_NEW_TOKENS = 40

def load_latest_checkpoint(model_dir: str):
    p = Path(model_dir)
    ckpts = sorted(p.glob("model_epoch*.pt"))
    if not ckpts:
        return None
    return str(ckpts[-1])

def safe_print(s: str):
    # Windows-safe print
    try:
        print(s)
    except UnicodeEncodeError:
        print(s.encode("utf-8", errors="replace").decode("utf-8"))

def top_k_sample(logits, k=TOP_K):
    probs = F.softmax(logits, dim=-1)
    topk_probs, topk_indices = torch.topk(probs, k)
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
    idx = topk_indices[torch.multinomial(topk_probs, 1)]
    return idx.item()

def main():
    print("Loading tokenizer...")
    tokenizer = RobertaTokenizerFast.from_pretrained(TOKENIZER_DIR, max_len=MAX_LEN)
    print("Vocab size:", tokenizer.vocab_size)

    print("Building model...")
    model = MiniTransformerLM(vocab_size=tokenizer.vocab_size,
                              embed_dim=EMBED_DIM,
                              num_heads=NUM_HEADS,
                              num_layers=NUM_LAYERS,
                              ff_dim=FF_DIM,
                              max_len=MAX_LEN,
                              pad_token_id=tokenizer.pad_token_id)
    model.to(DEVICE)

    ckpt = load_latest_checkpoint(MODEL_DIR)
    if ckpt:
        print("Loading checkpoint:", ckpt)
        state = torch.load(ckpt, map_location=DEVICE)
        model.load_state_dict(state["model"])
    model.eval()
    safe_print("Model loaded. Type 'exit' to quit.\n")

    while True:
        prompt = input("You: ")
        if prompt.strip().lower() == "exit":
            break
        # encode
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_LEN)
        input_ids = enc["input_ids"].to(DEVICE)
        for _ in range(MAX_NEW_TOKENS):
            with torch.no_grad():
                logits = model(input_ids, attention_mask=(input_ids != tokenizer.pad_token_id).long())
                next_logits = logits[0, -1, :]  # last token logits
                next_id = top_k_sample(next_logits, k=TOP_K)
                next_tensor = torch.tensor([[next_id]], device=DEVICE)
                input_ids = torch.cat([input_ids, next_tensor], dim=1)
        generated = input_ids[0].cpu().tolist()
        # decode but remove possible leading special tokens if any
        text = tokenizer.decode(generated, skip_special_tokens=True)
        safe_print("LLM: " + text)

if __name__ == "__main__":
    main()
