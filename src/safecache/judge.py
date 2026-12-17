"""Gate 3: a small LLM decides if a saved question asks for exactly the same fact as the new one.

The judge reads both questions and answers Yes or No. We do not sample text. We read the model's
next-token logits once and return P(Yes) / (P(Yes) + P(No)), a score in [0, 1] that can be
thresholded and calibrated like the learned scorer. One forward pass per pair, no generation loop.

Only candidates the learned scorer is unsure about are sent here (see scripts/eval_judge.py).

The prompt is domain-neutral: SafeCache is meant for any RAG corpus. A deployment can add one line
about its corpus with `domain_hint` (config: judge.domain_hint); nothing else is domain-specific.

Two backends return the same score from the same prompt text, so every experiment script works with both:
  hf    Hugging Face transformers. Runs on CUDA, Apple MPS or CPU. Precision: fp32/fp16/bf16, plus
        bitsandbytes `int8` and `nf4` (CUDA only) and `ckpt` (a checkpoint that is already quantized,
        e.g. an AWQ or GPTQ repo).
  vllm  vLLM engine (CUDA only). One prompt, one generated token, read the Yes/No logprobs.
        Quantization: `fp8` (from an fp16 checkpoint, on the fly), `awq`, `gptq`, `bitsandbytes`,
        or `ckpt` (the checkpoint says how it is quantized, e.g. llm-compressor int8).
Use make_judge(...) to build one. Nothing here is GPU-specific: the GPU only shows up in the arguments.
"""
import hashlib
import math
import subprocess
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
VLLM_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
HF_QUANT = ("none", "int8", "nf4", "ckpt")
VLLM_QUANT = {"none": None, "fp8": "fp8", "awq": "awq", "gptq": "gptq", "bitsandbytes": "bitsandbytes",
              "ckpt": None}


def gpu_memory_used_mb():
    """GPU memory in use right now, from nvidia-smi (sums all GPUs). None if there is no NVIDIA driver."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL)
        return float(sum(float(x) for x in out.split()))
    except Exception:
        return None


def gpu_utilization_pct():
    """GPU compute utilisation right now (max over GPUs). On a shared GPU a value above ~0 before a timed run means
    someone else is computing and the latency is noisy. None if there is no NVIDIA driver."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL)
        return max(float(x) for x in out.split())
    except Exception:
        return None


class _JudgeBase:
    """Prompt, token ids and cache key. Shared by both backends so they always see the same text."""
    backend = "base"

    def __init__(self, model_name, dtype, quant, domain_hint=None):
        from transformers import AutoTokenizer
        self.name, self.dtype, self.quant = model_name, dtype, quant
        self.system = SYSTEM + (DOMAIN_LINE.format(hint=domain_hint) if domain_hint else "")
        # changes whenever the prompt text changes, so cached judge scores are never reused across prompts
        self.prompt_id = hashlib.sha256((self.system + USER).encode()).hexdigest()[:10]
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"                     # the last position is the answer slot
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.yes = self._token_id("Yes")
        self.no = self._token_id("No")

    @property
    def tag(self):
        """Names one precision/backend setup. Part of every cache file and result name."""
        return f"{self.backend}-{self.quant}-{self.dtype}"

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

    def timed_score_one(self, a, b):
        """Batch of one, as on the request path. Returns (P(Yes), seconds)."""
        t0 = time.perf_counter()
        p = self.score([(a, b)], batch_size=1)[0]
        return p, time.perf_counter() - t0

    def weights_mb(self):
        return None

    def info(self):
        return {"backend": self.backend, "model": self.name, "dtype": self.dtype, "quant": self.quant,
                "tag": self.tag, "prompt_id": self.prompt_id, "weights_mb": self.weights_mb()}


class Judge(_JudgeBase):
    """Hugging Face backend. Call signature is unchanged from the original; `quant` is new."""
    backend = "hf"

    def __init__(self, model_name, device="cpu", dtype="fp16", domain_hint=None, quant="none"):
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        if quant not in HF_QUANT:
            raise ValueError(f"hf quant must be one of {HF_QUANT}, got {quant!r}")
        super().__init__(model_name, dtype, quant, domain_hint)
        self.device = device
        td = TORCH_DTYPES[dtype]
        if quant == "none":
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=td).to(device).eval()
        else:
            if not str(device).startswith("cuda"):
                raise ValueError(f"quant={quant!r} needs a CUDA device, got {device!r}")
            kw = {"dtype": td, "device_map": {"": device}}
            if quant == "int8":
                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            elif quant == "nf4":
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=td)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()   # ckpt: as saved

    def weights_mb(self):
        return self.model.get_memory_footprint() / 1e6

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


class VLLMJudge(_JudgeBase):
    """vLLM backend. UNTESTED until run on a CUDA machine: scripts/judge_parity_spike.py checks it
    against the Hugging Face backend first.

    P(Yes) is a two-way softmax over the Yes and No logprobs of the single generated token, so it does
    not matter whether vLLM reports raw or renormalised logprobs. If one of the two is missing from the
    returned top logprobs, it is set just below the smallest returned value and counted in n_missing."""
    backend = "vllm"
    TOP = 20

    def __init__(self, model_name, dtype="fp16", domain_hint=None, quant="none",
                 gpu_memory_utilization=0.80, max_model_len=1024, enable_prefix_caching=True):
        from vllm import LLM, SamplingParams
        if quant not in VLLM_QUANT:
            raise ValueError(f"vllm quant must be one of {tuple(VLLM_QUANT)}, got {quant!r}")
        super().__init__(model_name, dtype, quant, domain_hint)
        self.n_missing = 0
        self.sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=self.TOP,
                                 allowed_token_ids=[self.yes, self.no])
        self.llm = LLM(model=model_name, dtype=VLLM_DTYPES[dtype], quantization=VLLM_QUANT[quant],
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                       enable_prefix_caching=enable_prefix_caching, seed=0)

    def score(self, pairs, batch_size=None, kind="q"):
        """batch_size is ignored: vLLM schedules the whole list itself (continuous batching).
        kind="a" scores (new_question, cached_answer) pairs with the answer prompt, as in the HF backend."""
        make = self.prompt if kind == "q" else self.prompt_answer
        outs = self.llm.generate([make(a, b) for a, b in pairs], self.sp, use_tqdm=False)
        probs = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            floor = min(v.logprob for v in lp.values()) - 1.0
            ly = lp[self.yes].logprob if self.yes in lp else floor
            ln = lp[self.no].logprob if self.no in lp else floor
            self.n_missing += (self.yes not in lp) + (self.no not in lp)
            probs.append(1.0 / (1.0 + math.exp(ln - ly)))
        return probs


def make_judge(model_name, backend="hf", device="cpu", dtype="fp16", domain_hint=None, quant="none",
               gpu_memory_utilization=0.80, max_model_len=1024):
    if backend == "hf":
        return Judge(model_name, device=device, dtype=dtype, domain_hint=domain_hint, quant=quant)
    if backend == "vllm":
        return VLLMJudge(model_name, dtype=dtype, domain_hint=domain_hint, quant=quant,
                         gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len)
    raise ValueError(f"backend must be 'hf' or 'vllm', got {backend!r}")
