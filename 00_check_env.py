"""Step 1 check: is PyTorch installed with a CUDA build that supports the RTX 5060 Ti (Blackwell, sm_120)?"""
import sys

print("Python:", sys.version.split()[0])
try:
    import torch, torchvision
except ImportError as e:
    sys.exit(f"PyTorch not installed in this venv: {e}\nSee README step 1.")

print("torch:", torch.__version__, "| torchvision:", torchvision.__version__, "| CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("CUDA not available. Install the cu128 build (README step 1) and update the NVIDIA driver.")

name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
archs = torch.cuda.get_arch_list()
print(f"GPU: {name} | compute capability {cap[0]}.{cap[1]} | VRAM {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print("Kernels built for:", archs)
if cap[0] >= 12 and not any(a.startswith("sm_12") for a in archs):
    sys.exit("This PyTorch build has no sm_120 kernels -> 'no kernel image' errors. Reinstall with the cu128 index (README step 1).")

x = torch.randn(1024, 1024, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = x @ x
from torchvision.ops import nms, roi_align
b = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=torch.float, device="cuda")
keep = nms(b, torch.tensor([0.9, 0.8], device="cuda"), 0.5)
r = roi_align(torch.randn(1, 8, 32, 32, device="cuda"), [b], output_size=7)
print("bf16 matmul, NMS and RoIAlign on GPU: OK")
print("All good - continue with step 2 (01_download.py).")
