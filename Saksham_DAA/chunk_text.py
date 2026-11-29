import re
import json

input_file = "data/book.txt"
output_file = "data/chunks.json"

# Read the extracted book
with open(input_file, "r", encoding="utf-8") as f:
    text = f.read()

# Clean excessive spaces and blank lines
text = re.sub(r'\n+', '\n', text)
text = re.sub(r'[ \t]+', ' ', text)

# Split into words
words = text.split()

# Chunk settings
chunk_size = 800
overlap = 100

chunks = []

start = 0
chunk_id = 0

while start < len(words):

    end = start + chunk_size

    chunk_words = words[start:end]

    chunk_text = " ".join(chunk_words)

    chunks.append({
        "chunk_id": chunk_id,
        "text": chunk_text
    })

    chunk_id += 1

    start += chunk_size - overlap

# Save chunks
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2, ensure_ascii=False)

print("Total words:", len(words))
print("Total chunks:", len(chunks))
print("Chunks saved to:", output_file)