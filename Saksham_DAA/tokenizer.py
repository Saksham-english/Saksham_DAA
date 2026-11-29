import re
import json

# -----------------------------
# 1. Load the book
# -----------------------------

with open("data/book.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Book loaded.")
print("Characters:", len(text))


# -----------------------------
# 2. Tokenize the text
# -----------------------------

def tokenize(text):
    # Keep words and punctuation as separate tokens
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return tokens


tokens = tokenize(text)

print("Total tokens:", len(tokens))


# -----------------------------
# 3. Create vocabulary
# -----------------------------

vocab = sorted(set(tokens))

print("Vocabulary size:", len(vocab))


# -----------------------------
# 4. Add special tokens
# -----------------------------

special_tokens = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>"
]

vocab = special_tokens + vocab


# -----------------------------
# 5. Create token → ID
# -----------------------------

token_to_id = {
    token: i
    for i, token in enumerate(vocab)
}


# -----------------------------
# 6. Create ID → token
# -----------------------------

id_to_token = {
    i: token
    for token, i in token_to_id.items()
}


# -----------------------------
# 7. Convert tokens to IDs
# -----------------------------

token_ids = [
    token_to_id.get(token, token_to_id["<UNK>"])
    for token in tokens
]


# -----------------------------
# 8. Save tokenizer
# -----------------------------

with open("data/tokenizer.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "token_to_id": token_to_id,
            "id_to_token": id_to_token
        },
        f,
        indent=2,
        ensure_ascii=False
    )


# -----------------------------
# 9. Display examples
# -----------------------------

print("\nFirst 30 tokens:")
print(tokens[:30])

print("\nFirst 30 token IDs:")
print(token_ids[:30])

print("\nTokenizer saved to:")
print("data/tokenizer.json")