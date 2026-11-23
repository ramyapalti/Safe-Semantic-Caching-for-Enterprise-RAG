"""Device and precision choices, and timing that stays correct on CUDA.

CUDA work is asynchronous: a call can return before the GPU has finished. Timing GPU work therefore
needs sync() before reading the clock. Copying a result to the CPU (.cpu(), .numpy()) also waits for
the GPU, which is why the original embed timing was already correct.
"""
import subprocess

import torch

DTYPES = ("fp32", "tf32", "bf16", "fp16")
TORCH_DTYPES = {"fp32": torch.float32, "tf32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def resolve_device(name="auto"):
    name = name or "auto"
    if name == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"device '{name}' requested but PyTorch cannot see a GPU "
                               "(run `python -m scripts.check_env`; see docs/RUN_ON_H200.md)")
        return "cuda:0" if name == "cuda" else name
    return name


def set_precision(dtype):
    """fp32: strict fp32 matrix multiplies (the reference). tf32: fp32 storage, TF32 tensor-core multiplies.
    bf16/fp16: weights are cast to that type (done in Embedder). Process-wide PyTorch setting."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
    torch.set_float32_matmul_precision("high" if dtype == "tf32" else "highest")


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _driver_version():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                      text=True, stderr=subprocess.DEVNULL)
        return out.strip().splitlines()[0]
    except Exception:
        return None


def runtime_info(device):
    device = str(device)
    info = {"device": device, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cpu_threads": torch.get_num_threads()}
    if device.startswith("cuda") and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(torch.device(device).index or 0)
        info.update({"gpu_name": p.name, "gpu_memory_gb": round(p.total_memory / 1e9, 1),
                     "compute_capability": f"{p.major}.{p.minor}",
                     "cudnn": torch.backends.cudnn.version(), "driver": _driver_version()})
    return info