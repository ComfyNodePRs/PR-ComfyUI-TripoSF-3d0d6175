"""TripoSFEncode node for encoding mesh to latent space."""

import time
import torch
from typing import Any, Dict

from .utils import setup_triposf_imports

# Setup imports for TripoSF modules
setup_triposf_imports()
from triposf.modules import sparse as sp


class TripoSFEncode:
    """
    Encode preprocessed mesh data to TripoSF latent space.

    This node runs the encoder portion of TripoSF VAE to produce
    a latent representation that can be manipulated or decoded.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("TRIPOSF_MODEL", {
                    "tooltip": "TripoSF model from (Down)Load TripoSF Model node"
                }),
                "preprocessed": ("TRIPOSF_DATA", {
                    "tooltip": "Preprocessed data from TripoSF Preprocess node"
                }),
            },
            "optional": {
                "sample_posterior": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "If True, sample from posterior distribution. If False, use mode (deterministic)."
                }),
            }
        }

    RETURN_TYPES = ("TRIPOSF_LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Latent representation for decoding or manipulation",)
    FUNCTION = "encode"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Encode mesh to TripoSF latent space for manipulation or visualization."

    def encode(
        self,
        model: Dict[str, Any],
        preprocessed: Dict[str, Any],
        sample_posterior: bool = True,
    ):
        """
        Encode preprocessed mesh data to latent space.

        Args:
            model: Model wrapper dict from load_model
            preprocessed: Preprocessed data dict from preprocess
            sample_posterior: Whether to sample from posterior or use mode

        Returns:
            Tuple containing TRIPOSF_LATENT dict
        """
        print(f"[TripoSF] Encoding to latent space (sample_posterior={sample_posterior})")

        # Get model components
        model_instance = model["model"]
        device = model["device"]
        dtype = model["dtype"]

        # Get preprocessed data
        sparse_voxels = preprocessed["sparse_voxels"]
        points_sample = preprocessed["points_sample"]
        mesh_info = preprocessed.get("mesh_info", {})

        # Move to device
        sparse_voxels = sparse_voxels.to(device)
        points_sample = points_sample.to(device)

        # Prepare voxel coords with batch index: [batch_idx, x, y, z]
        sparse_voxels_sp = torch.cat(
            [torch.zeros_like(sparse_voxels[..., :1]), sparse_voxels],
            dim=-1
        ).int()

        print(f"[TripoSF] Input: {sparse_voxels_sp.shape[0]} voxels, {points_sample.shape[0]} sampled points")

        start_time = time.time()

        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype):
                # Step 1: Local point cloud encoding (needs float32 for precision)
                with torch.amp.autocast('cuda', dtype=torch.float32):
                    sparse_pc_features = model_instance.local_pc_encoder(
                        points_sample[None],  # Add batch dimension
                        sparse_voxels_sp,
                        res=model_instance.cfg.resolution,
                        bbox_size=(-0.5, 0.5)
                    )

                # Step 2: Create sparse tensor
                sparse_tensor = sp.SparseTensor(sparse_pc_features, sparse_voxels_sp)

                # Step 3: VAE encoding (uses flash attention, needs fp16/bf16)
                latent, posterior = model_instance.encoder(
                    sparse_tensor,
                    sample_posterior=sample_posterior
                )

        encode_time = time.time() - start_time
        print(f"[TripoSF] Encoding completed in {encode_time:.2f}s")
        print(f"[TripoSF] Latent: {latent.feats.shape[0]} voxels, {latent.feats.shape[1]} channels")

        # Package output
        latent_output = {
            "sparse_tensor": latent,
            "coords": latent.coords.cpu(),
            "feats": latent.feats.cpu(),
            "resolution": model_instance.cfg.resolution,
            "posterior": posterior,
            "device": device,
            "dtype": dtype,
            "metadata": {
                "source": mesh_info,
                "sample_posterior": sample_posterior,
                "encode_time": encode_time,
                "num_voxels": latent.feats.shape[0],
                "latent_channels": latent.feats.shape[1],
            }
        }

        return (latent_output,)


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFEncode": TripoSFEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFEncode": "TripoSF Encode",
}
