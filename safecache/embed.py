"""BGE-M3 dense embeddings: 1024 floats per text, normalized (so dot product = cosine)."""
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_path, device=None):
        self.model = SentenceTransformer(model_path, device=device)
        self.model.max_seq_length = 512        # questions are short

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")