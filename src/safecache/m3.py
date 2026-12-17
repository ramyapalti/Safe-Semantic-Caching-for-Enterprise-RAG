"""BGE-M3 with all three outputs from ONE forward pass: dense, sparse (lexical weights), ColBERT.

sentence-transformers only exposes the dense [CLS] vector. The model repo also ships two small
linear heads (sparse_linear.pt, colbert_linear.pt) that turn the same last hidden states into
per-token weights and per-token vectors. This mirrors FlagEmbedding's BGEM3FlagModel without the
extra dependency:

  dense   = normalize(h[CLS])
  sparse  = {token_id: max relu(sparse_linear(h_t))}  over non-special tokens
  colbert = normalize(colbert_linear(h_t))            for tokens after [CLS]

Scores (BGE-M3 paper, Chen et al. 2024):
  dense   q·p
  sparse  sum over shared tokens of w_q[t] * w_p[t]
  colbert mean over q tokens of max over p tokens of q_i·p_j  (asymmetric; we average both ways)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class M3Encoder:
    def __init__(self, model_path, device="cpu"):
        self.device = device
        path = Path(model_path)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(device).eval()
        hidden = self.model.config.hidden_size
        self.sparse_linear = torch.nn.Linear(hidden, 1)
        self.sparse_linear.load_state_dict(torch.load(path / "sparse_linear.pt", map_location="cpu"))
        self.colbert_linear = torch.nn.Linear(hidden, hidden)
        self.colbert_linear.load_state_dict(torch.load(path / "colbert_linear.pt", map_location="cpu"))
        self.sparse_linear.to(device).eval()
        self.colbert_linear.to(device).eval()
        self.special = {self.tok.cls_token_id, self.tok.eos_token_id, self.tok.pad_token_id,
                        self.tok.unk_token_id}

    @torch.inference_mode()
    def encode(self, texts, outputs=("dense", "sparse", "colbert"), batch_size=32):
        dense, sparse, colbert = [], [], []
        for i in range(0, len(texts), batch_size):
            batch = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                             max_length=512, return_tensors="pt").to(self.device)
            h = self.model(**batch).last_hidden_state
            if "dense" in outputs:
                dense.append(F.normalize(h[:, 0].float(), dim=-1).cpu().numpy())
            if "sparse" in outputs:
                w = torch.relu(self.sparse_linear(h)).squeeze(-1).float().cpu().numpy()
                ids = batch["input_ids"].cpu().numpy()
                for row_ids, row_w in zip(ids, w):
                    d = {}
                    for t, x in zip(row_ids.tolist(), row_w.tolist()):
                        if t not in self.special and x > 0:
                            d[t] = max(d.get(t, 0.0), x)
                    sparse.append(d)
            if "colbert" in outputs:
                c = F.normalize(self.colbert_linear(h[:, 1:]).float(), dim=-1)
                lengths = batch["attention_mask"].sum(1).tolist()
                for row, n in zip(c, lengths):
                    colbert.append(row[: n - 1].cpu().numpy())   # drop padding; [CLS] already dropped
        out = {}
        if dense:
            out["dense"] = np.concatenate(dense).astype("float32")
        if "sparse" in outputs:
            out["sparse"] = sparse
        if "colbert" in outputs:
            out["colbert"] = colbert
        return out


def sparse_score(a, b):
    if len(a) > len(b):
        a, b = b, a
    return float(sum(w * b[t] for t, w in a.items() if t in b))


def colbert_score(q, p):
    """Symmetric late-interaction score: average of the q->p and p->q MaxSim means."""
    s = q @ p.T
    return float(0.5 * (s.max(1).mean() + s.max(0).mean()))
