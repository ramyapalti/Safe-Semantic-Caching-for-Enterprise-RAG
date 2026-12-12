"""Gate 3: a small LLM decides if a saved question asks for exactly the same fact as the new one.

The judge reads both questions and answers Yes or No. We do not sample text. We read the model's
next-token logits once and return P(Yes) / (P(Yes) + P(No)), a score in [0, 1] that can be
thresholded and calibrated like the learned scorer. One forward pass per pair, no generation loop.

Only candidates the learned scorer is unsure about are sent here (see scripts/eval_judge.py).

The prompt is domain-neutral: SafeCache is meant for any RAG corpus. A deployment can add one line
about its corpus with `domain_hint` (config: judge.domain_hint); nothing else is domain-specific.
"""
import hashlib
import time

import torch

SYSTEM = ("You check whether two questions ask for exactly the same information, so that one saved "
          "answer would correctly and completely answer both.")
DOMAIN_LINE = " The questions are about {hint}."
USER = ("Question A: {a}\n"
        "Question B: {b}\n\n"
        "Would the correct answer to Question A also be a correct and complete answer to Question B? "
        "Check every detail that changes the answer: who or what it is about (people, organisations, "
        "products, places), the time or period, any version, unit or condition, and which value or "
        "attribute is asked for. Different wording is fine if the information asked for is the same. "
        "Answer only Yes or No.")

# Second prompt (from starship204's `pipeline` branch): does the cached ANSWER answer the new question?
ANS_SYSTEM = "You check whether a saved answer correctly answers a new question."
ANS_USER = ("Question: {a}\nSaved answer: {b}\n\n"
            "Is the saved answer a correct and complete answer to this exact question? Check every detail that "
            "changes the answer: who or what it is about, the time or period, any version, unit, basis or "
            "condition, and which value is asked for. If the answer is about something else, answer No. "
            "Answer only Yes or No.")

TORCH_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class Judge:
    def __init__(self, model_name, device="cpu", dtype="fp16", domain_hint=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.device, self.dtype = model_name, device, dtype
        self.system = SYSTEM + (DOMAIN_LINE.format(hint=domain_hint) if domain_hint else "")
        # changes whenever the prompt text changes, so cached judge scores are never reused across prompts
        self.prompt_id = hashlib.sha256((self.system + USER).encode()).hexdigest()[:10]
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"                     # the last position is the answer slot
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=TORCH_DTYPES[dtype]).to(device).eval()
        self.yes = self._token_id("Yes")
        self.no = self._token_id("No")

    def _token_id(self, word):
        ids = self.tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{word!r} is not a single token for {self.name}: {ids}")
        return ids[0]

    def prompt(self, a, b):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": USER.format(a=a, b=b)}]
        # enable_thinking=False turns off Qwen3's reasoning block; other templates ignore it
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def prompt_answer(self, question, answer):
        msgs = [{"role": "system", "content": ANS_SYSTEM},
                {"role": "user", "content": ANS_USER.format(a=question, b=answer)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    @torch.inference_mode()
    def score(self, pairs, batch_size=16, kind="q"):
        """pairs: list of (new_question, cached_question), or with kind="a" (new_question, cached_answer).
        Returns P(Yes) for each pair."""
        make = self.prompt if kind == "q" else self.prompt_answer
        out = []
        for i in range(0, len(pairs), batch_size):
            texts = [make(a, b) for a, b in pairs[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
            logits = self.model(**enc).logits[:, -1, :].float()
            two = torch.stack([logits[:, self.yes], logits[:, self.no]], dim=-1)
            out.extend(torch.softmax(two, dim=-1)[:, 0].cpu().tolist())   # .cpu() waits for the GPU
        return out

    def timed_score_one(self, a, b):
        """Batch of one, as on the request path. Returns (P(Yes), seconds)."""
        t0 = time.perf_counter()
        p = self.score([(a, b)], batch_size=1)[0]
        return p, time.perf_counter() - t0
