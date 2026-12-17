"""Small local chat LLM for structured (JSON) outputs: question frames and generated question families.

Greedy decoding, thinking mode off for Qwen3, batched generation with left padding.
"""
import json
import re

import torch

TORCH_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class ChatLLM:
    def __init__(self, model_name, device="cpu", dtype="fp16"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.device, self.dtype = model_name, device, dtype
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=TORCH_DTYPES[dtype]).to(device).eval()

    def _render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    @torch.inference_mode()
    def generate(self, conversations, max_new_tokens=256, batch_size=8):
        """conversations: list of message lists. Returns the generated text for each, in order."""
        out = []
        for i in range(0, len(conversations), batch_size):
            texts = [self._render(m) for m in conversations[i:i + batch_size]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            out.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        return out


def parse_json(text):
    """First JSON object in the text, or None. Tolerates ```json fences and text around the object."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:k + 1])
                except json.JSONDecodeError:
                    return None
    return None
