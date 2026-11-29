from sentence_transformers import SentenceTransformer
import json
import numpy as np

input_file = "data/chunks.json"
output_file = "data/embeddings.npy"

with open(input_file, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("Total chunks:", len(chunks))

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [chunk["text"] for chunk in chunks]

print("Creating embeddings...")
embeddings = model.encode(
    texts,
    show_progress_bar=True
)

np.save(output_file, embeddings)

print("Done!")
print("Embedding shape:", embeddings.shape)
print("Saved to:", output_file)