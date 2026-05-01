# my_llm_project/training/scripts/train_tokenizer.py
import os
import json
from tokenizers import ByteLevelBPETokenizer

DATA_PATH = r"C:\projects\New folder\external_apis_list\clean_text_data.jsonl"
TOKENIZER_DIR = r"my_llm_project/model/tokenizer"

def main():
    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    print("Loading dataset...")
    texts = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                text = obj.get("text", "").strip()
                if text:
                    texts.append(text)
            except json.JSONDecodeError:
                continue

    if not texts:
        raise ValueError("No valid text data found for tokenizer training!")

    print(f"Training tokenizer on {len(texts)} text samples...")
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(texts, vocab_size=30000, min_frequency=2, special_tokens=[
        "<s>", "<pad>", "</s>", "<unk>", "<mask>"
    ])

    tokenizer.save_model(TOKENIZER_DIR)
    print("Tokenizer training complete!")
    print(f"Saved vocab.json, merges.txt, and tokenizer.json to {TOKENIZER_DIR}")

if __name__ == "__main__":
    main()
