import json
import numpy as np

# Load tokenizer
with open("data/tokenizer.json", "r", encoding="utf-8") as f:
    tokenizer = json.load(f)

token_to_id = tokenizer["token_to_id"]

# Load book
with open("data/book.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Same tokenization method we used before
import re

tokens = re.findall(r"\w+|[^\w\s]", text)

# Convert tokens to IDs
token_ids = [
    token_to_id.get(token, token_to_id["<UNK>"])
    for token in tokens
]

# Convert to numpy array
token_ids = np.array(token_ids, dtype=np.int64)

# Save
np.save("data/token_ids.npy", token_ids)

print("Dataset prepared!")
print("Total tokens:", len(token_ids))
print("First 50 token IDs:")
print(token_ids[:50])
print("Saved to: data/token_ids.npy")