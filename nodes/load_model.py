"""DownloadAndLoadTripoSFModel node for loading TripoSF inference model."""

import os
import torch
from pathlib import Path
from typing import Any

from .utils import (
    _MODEL_CACHE,
    get_triposf_path,
    get_triposf_models_path,
    setup_triposf_imports,
    get_device,
    get_dtype,
)


class DownloadAndLoadTripoSFModel:
    """
    Download (if needed) and load the TripoSF VAE model.

    This node downloads the checkpoint from HuggingFace if not present,
    then loads the model for inference. Models are cached globally.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (["TripoSFVAE_1024"], {
                    "default": "TripoSFVAE_1024",
                    "tooltip": "TripoSF model variant (1024 = 1024x1024x1024 output resolution)"
                }),
            },
            "optional": {
                "dtype": (["auto", "bfloat16", "float16", "float32"], {
                    "default": "auto",
                    "tooltip": "Model precision: auto (detect GPU), bfloat16 (RTX 30xx+), float16, float32"
                }),
            }
        }

    RETURN_TYPES = ("TRIPOSF_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("TripoSF model for mesh reconstruction",)
    FUNCTION = "load_model"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Download and load TripoSF model for high-resolution mesh reconstruction."

    def load_model(self, model: str, dtype: str = "auto"):
        """
        Load the TripoSF model.

        Args:
            model: Model variant name
            dtype: Model precision

        Returns:
            Tuple containing the model wrapper dict
        """
        print(f"[TripoSF] Loading model: {model}")

        device = get_device()
        torch_dtype = get_dtype(dtype, device)

        # Check CUDA availability
        if device.type == "cpu":
            print("[TripoSF] WARNING: CUDA not available, running on CPU will be extremely slow!")
        else:
            gpu_props = torch.cuda.get_device_properties(0)
            vram_gb = gpu_props.total_memory / (1024**3)
            if vram_gb < 12:
                print(
                    f"[TripoSF] WARNING: GPU has {vram_gb:.1f} GB VRAM. "
                    "TripoSF requires 12GB+ VRAM for full resolution."
                )

        # Cache key
        cache_key = f"{model}_{dtype}"

        # Return cached model if available
        if cache_key in _MODEL_CACHE:
            print(f"[TripoSF] Using cached model")
            return (_MODEL_CACHE[cache_key],)

        # Download checkpoint if needed
        checkpoint_path = self._get_or_download_checkpoint(model)

        # Get config path
        config_path = self._get_config_path(model)

        # Setup imports
        setup_triposf_imports()

        # Load model
        try:
            from inference import TripoSFVAEInference
        except ImportError as e:
            raise ImportError(
                f"Failed to import TripoSFVAEInference: {e}\n"
                "Please ensure TripoSF is properly installed."
            ) from e

        # Update config with checkpoint path
        from omegaconf import OmegaConf

        config = OmegaConf.load(str(config_path))
        config.weight = str(checkpoint_path)

        # Create model
        print(f"[TripoSF] Creating model from config...")
        model_instance = TripoSFVAEInference(config).to(device)
        model_instance.eval()

        # Create wrapper dict
        model_wrapper = {
            "model": model_instance,
            "config": config,
            "dtype": torch_dtype,
            "device": device,
        }

        # Cache
        _MODEL_CACHE[cache_key] = model_wrapper
        print(f"[TripoSF] Model loaded successfully")

        return (model_wrapper,)

    @classmethod
    def _get_config_path(cls, model_name: str) -> Path:
        """Get path to config file."""
        triposf_path = get_triposf_path()
        config_map = {
            "TripoSFVAE_1024": triposf_path / "configs" / "TripoSFVAE_1024.yaml",
        }
        if model_name not in config_map:
            raise ValueError(f"Unknown model: {model_name}")
        return config_map[model_name]

    @classmethod
    def _get_or_download_checkpoint(cls, model_name: str) -> Path:
        """
        Get checkpoint path, downloading if necessary.

        Args:
            model_name: Model variant name

        Returns:
            Path to checkpoint file
        """
        models_dir = get_triposf_models_path()

        # Map model names to checkpoint info
        checkpoint_info = {
            "TripoSFVAE_1024": {
                "filename": "pretrained_TripoSFVAE_256i1024o.safetensors",
                "repo_id": "VAST-AI/TripoSF",
            }
        }

        if model_name not in checkpoint_info:
            raise ValueError(f"Unknown model: {model_name}")

        info = checkpoint_info[model_name]
        checkpoint_path = models_dir / info["filename"]

        # Check if already exists
        if checkpoint_path.exists():
            print(f"[TripoSF] Found checkpoint: {checkpoint_path}")
            return checkpoint_path

        # Download from HuggingFace
        print(f"[TripoSF] Downloading checkpoint from HuggingFace...")
        cls._download_checkpoint(info["repo_id"], info["filename"], models_dir)

        if not checkpoint_path.exists():
            raise RuntimeError(f"Download completed but checkpoint not found: {checkpoint_path}")

        return checkpoint_path

    @classmethod
    def _download_checkpoint(cls, repo_id: str, filename: str, target_dir: Path):
        """
        Download checkpoint from HuggingFace.

        Args:
            repo_id: HuggingFace repository ID
            filename: File to download
            target_dir: Target directory
        """
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            from huggingface_hub import hf_hub_download

            print(f"[TripoSF] Downloading {filename} from {repo_id}...")

            hf_hub_download(
                repo_id=repo_id,
                filename=f"ckpts/{filename}",
                local_dir=str(target_dir),
                local_dir_use_symlinks=False,
            )

            # Move from ckpts subdirectory to target dir
            downloaded_path = target_dir / "ckpts" / filename
            if downloaded_path.exists():
                import shutil
                shutil.move(str(downloaded_path), str(target_dir / filename))
                # Clean up ckpts dir if empty
                ckpts_dir = target_dir / "ckpts"
                if ckpts_dir.exists() and not list(ckpts_dir.iterdir()):
                    ckpts_dir.rmdir()

            print(f"[TripoSF] Download complete: {target_dir / filename}")

        except ImportError:
            raise ImportError(
                "huggingface_hub is required for downloading checkpoints. "
                "Please install it: pip install huggingface-hub"
            )
        except Exception as e:
            raise RuntimeError(f"Download failed: {e}") from e


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "DownloadAndLoadTripoSFModel": DownloadAndLoadTripoSFModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DownloadAndLoadTripoSFModel": "(Down)Load TripoSF Model",
}
