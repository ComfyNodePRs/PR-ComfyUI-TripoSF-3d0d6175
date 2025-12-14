#!/usr/bin/env python
# MIT License
# Copyright (c) 2025 ComfyUI-TripoSF Contributors

"""
Install script for ComfyUI-TripoSF dependencies.

Usage:
    python install.py
"""

import subprocess
import sys


# Pre-built wheel URLs for flash-attn (from mjun0812/flash-attention-prebuild-wheels)
FLASH_ATTN_WHEELS = {
    # (cuda_suffix, torch_version, python_version): wheel_url
    ("cu128", "2.8", "3.10"): "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.5.4/flash_attn-2.8.3%2Bcu128torch2.8-cp310-cp310-linux_x86_64.whl",
    ("cu128", "2.8", "3.11"): "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.5.4/flash_attn-2.8.3%2Bcu128torch2.8-cp311-cp311-linux_x86_64.whl",
    ("cu128", "2.8", "3.12"): "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.5.4/flash_attn-2.8.3%2Bcu128torch2.8-cp312-cp312-linux_x86_64.whl",
}


def get_torch_info():
    """Get PyTorch version and CUDA suffix."""
    import torch

    torch_version = torch.__version__.split("+")[0]

    if torch.cuda.is_available() and torch.version.cuda:
        cuda_suffix = "cu" + torch.version.cuda.replace(".", "")
    else:
        cuda_suffix = "cpu"

    return torch_version, cuda_suffix


def install_torch_scatter():
    """Install torch-scatter from PyG wheel index."""
    torch_version, cuda_suffix = get_torch_info()

    wheel_url = f"https://data.pyg.org/whl/torch-{torch_version}+{cuda_suffix}.html"

    print(f"[TripoSF] PyTorch {torch_version} with {cuda_suffix}")
    print(f"[TripoSF] Installing torch-scatter from {wheel_url}")

    cmd = [
        sys.executable, "-m", "pip", "install",
        "torch-scatter",
        "-f", wheel_url,
    ]

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("[TripoSF] torch-scatter installed successfully")
    else:
        print("[TripoSF] Failed to install torch-scatter")
        sys.exit(1)


def install_flash_attn():
    """Install flash-attn from pre-built wheel."""
    torch_version, cuda_suffix = get_torch_info()
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"

    # Get major.minor torch version
    torch_major_minor = ".".join(torch_version.split(".")[:2])

    key = (cuda_suffix, torch_major_minor, python_version)

    if key not in FLASH_ATTN_WHEELS:
        print(f"[TripoSF] No pre-built flash-attn wheel for {key}")
        print("[TripoSF] Attempting pip install flash-attn (may need to build from source)...")
        cmd = [sys.executable, "-m", "pip", "install", "flash-attn"]
    else:
        wheel_url = FLASH_ATTN_WHEELS[key]
        print(f"[TripoSF] Installing flash-attn from {wheel_url}")
        cmd = [sys.executable, "-m", "pip", "install", wheel_url]

    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("[TripoSF] flash-attn installed successfully")
    else:
        print("[TripoSF] Failed to install flash-attn")
        sys.exit(1)


def install_spconv():
    """Install spconv-cu126 (works with CUDA 12.6-12.8)."""
    print("[TripoSF] Installing spconv-cu126...")

    # Install cumm and spconv-cu126 (works with CUDA 12.8)
    # See: https://github.com/traveller59/spconv/issues/752
    cmd = [sys.executable, "-m", "pip", "install", "spconv-cu126"]
    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("[TripoSF] spconv installed successfully")
    else:
        print("[TripoSF] Failed to install spconv")
        sys.exit(1)


def install_other_deps():
    """Install other required dependencies."""
    deps = ["easydict", "jaxtyping"]

    print(f"[TripoSF] Installing: {', '.join(deps)}")

    cmd = [sys.executable, "-m", "pip", "install"] + deps
    subprocess.run(cmd)


if __name__ == "__main__":
    print("[TripoSF] Installing dependencies...")
    install_torch_scatter()
    install_flash_attn()
    install_spconv()
    install_other_deps()
    print("[TripoSF] Done!")
