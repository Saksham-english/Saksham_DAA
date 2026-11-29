from sentence_transformers import SentenceTransformer
import json
import numpy as np

# Load book chunks
with open("data/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

# Load vectors
embeddings = np.load("data/embeddings.npy")

# Load the same embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def search_book(question, top_k=5):

    # Convert question into a vector
    question_vector = model.encode(question)

    # Calculate cosine similarity
    similarities = np.dot(embeddings, question_vector) / (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(question_vector)
    )

    # Get the most relevant chunks
    best_indices = np.argsort(similarities)[::-1][:top_k]

    for rank, index in enumerate(best_indices, 1):
        print("\n" + "=" * 70)
        print("RESULT", rank)
        print("Similarity:", round(similarities[index], 4))
        print("=" * 70)
        print(chunks[index]["text"])


question = input("\nAsk something about your book: ")

search_book(question)