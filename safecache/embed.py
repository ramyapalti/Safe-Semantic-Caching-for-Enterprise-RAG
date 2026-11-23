# """BGE-M3 dense embeddings: 1024 floats per text, normalized (so dot product = cosine)."""
# from sentence_transformers import SentenceTransformer


# class Embedder:
#     def __init__(self, model_path, device=None):
#         self.model = SentenceTransformer(model_path, device=device)
#         self.model.max_seq_length = 512        # questions are short

#     def encode(self, texts):
#         return self.model.encode(texts, normalize_embeddings=True,
#                                  convert_to_numpy=True).astype("float32")

"""BGE-M3 dense embeddings: 1024 floats per text, normalized (so dot product = cosine).

Runs on CPU or GPU. On GPU, `dtype` picks the precision:
  fp32 reference | tf32 fp32 weights, TF32 matmuls | bf16 / fp16 weights cast to half precision.
Returned vectors are always float32 and re-normalized in float32: a bf16 vector can be ~0.4% off unit
length, which the cache's write check (|norm - 1| < 1e-3) would reject as invalid_entry.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from .device import TORCH_DTYPES, resolve_device, set_precision
from .providers import normalize


class Embedder:
    source = "online"

    def __init__(self, model_path, device=None, dtype="fp32", batch_size=64):
        self.device = resolve_device(device)
        self.dtype = dtype
        self.batch_size = batch_size
        if self.device == "cpu" and dtype != "fp32":
            raise ValueError("on CPU only dtype=fp32 is supported")
        set_precision(dtype)
        self.model = SentenceTransformer(model_path, device=self.device)
        self.model.max_seq_length = 512        # questions are short
        if dtype in ("bf16", "fp16"):
            self.model.to(TORCH_DTYPES[dtype])
        self.model.eval()

    @torch.inference_mode()
    def encode(self, texts):
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=False,
                                 convert_to_tensor=True, show_progress_bar=False)
        vecs = F.normalize(vecs.float(), dim=-1)
        return vecs.cpu().numpy()              # .cpu() waits for the GPU, so callers' timings are complete

    def warm_up(self, n=20):
        for _ in range(n):
            self.encode(["warm up the GPU clocks and kernels"])


class PrecomputedEmbeddings:
    """Vectors saved by scripts.precompute_embeddings, looked up by normalized question text.
    For quality-only sweeps: embed_s then measures a dictionary lookup, not the model."""

    def __init__(self, path):
        data = np.load(path)
        self.source = f"precomputed:{path}"
        self.by_text = dict(zip(data["texts"].tolist(), data["vectors"]))

    def encode(self, texts):
        return np.stack([self.by_text[normalize(t)] for t in texts]).astype("float32")

    def warm_up(self, n=0):
        pass


def make_embedder(cfg, device=None, embeddings=None):
    if embeddings:
        return PrecomputedEmbeddings(embeddings)
    rt = cfg.get("runtime", {})
    return Embedder(cfg["embedding"]["model_path"], device=device or rt.get("device"),
                    dtype=rt.get("dtype", "fp32"))