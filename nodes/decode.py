"""TripoSFDecode node for decoding latent space to mesh."""

import time
import torch
import trimesh
from typing import Any, Dict, Optional

from triposf.modules import sparse as sp


class TripoSFDecode:
    """
    Decode TripoSF latent representation back to mesh.

    This node runs the decoder portion of TripoSF VAE to reconstruct
    a high-resolution mesh from the latent representation. Optionally
    restores the mesh to its original scale/position if transform_stats
    are provided.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("TRIPOSF_MODEL", {
                    "tooltip": "TripoSF model from (Down)Load TripoSF Model node"
                }),
                "latent": ("TRIPOSF_LATENT", {
                    "tooltip": "Latent representation from TripoSF Encode node"
                }),
            },
            "optional": {
                "transform_stats": ("TRIPOSF_TRANSFORM_STATS", {
                    "tooltip": "Transform stats from TripoSF Encode to restore original scale/position"
                }),
                "pruning": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable for open surfaces (cloth, leaves, hair). Removes low-probability voxels."
                }),
            }
        }

    RETURN_TYPES = ("TRIMESH",)
    RETURN_NAMES = ("mesh",)
    OUTPUT_TOOLTIPS = ("Reconstructed mesh from latent space",)
    FUNCTION = "decode"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Decode TripoSF latent representation to mesh. Pass transform_stats to restore original scale/position."

    def decode(
        self,
        model: Dict[str, Any],
        latent: Dict[str, Any],
        transform_stats: Optional[Dict[str, Any]] = None,
        pruning: bool = False,
    ):
        """
        Decode latent representation to mesh.

        Args:
            model: Model wrapper dict from load_model
            latent: Latent representation from encode
            transform_stats: Optional transform stats to restore original scale/position
            pruning: Enable pruning for open surfaces

        Returns:
            Tuple containing reconstructed trimesh
        """
        print(f"[TripoSF] Decoding from latent space (pruning={pruning})")

        # Get model components
        model_instance = model["model"]
        device = model["device"]
        dtype = model["dtype"]

        # Get latent SparseTensor and move to device
        sparse_tensor = latent["sparse_tensor"]

        # Ensure tensor is on the correct device
        if sparse_tensor.device != device:
            sparse_tensor = sparse_tensor.to(device)

        num_voxels = sparse_tensor.feats.shape[0]
        print(f"[TripoSF] Decoding {num_voxels} latent voxels")

        start_time = time.time()

        # Update pruning config temporarily
        original_pruning = model_instance.cfg.pruning
        model_instance.cfg.pruning = pruning

        try:
            with torch.no_grad():
                with torch.amp.autocast('cuda', dtype=dtype):
                    mesh_result = model_instance.decoder(sparse_tensor, pruning=pruning)

        finally:
            # Restore original pruning setting
            model_instance.cfg.pruning = original_pruning

        decode_time = time.time() - start_time
        print(f"[TripoSF] Decoding completed in {decode_time:.2f}s")

        # mesh_result is a list of MeshExtractResult, take first element
        mesh_data = mesh_result[0]

        # Convert to trimesh
        vertices = mesh_data.vertices
        faces = mesh_data.faces

        if isinstance(vertices, torch.Tensor):
            vertices = vertices.cpu().numpy()
        if isinstance(faces, torch.Tensor):
            faces = faces.cpu().numpy()

        output_mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces
        )

        print(f"[TripoSF] Output mesh: {len(output_mesh.vertices)} vertices, {len(output_mesh.faces)} faces")

        # Apply inverse transform if transform_stats provided
        if transform_stats is not None:
            center = transform_stats["center"]
            scale = transform_stats["scale"]

            # Inverse of normalization:
            # 1. Scale back
            output_mesh.apply_scale(scale)
            # 2. Translate back
            output_mesh.apply_translation(center)

            print(f"[TripoSF] Restored to original scale (scale={scale:.4f})")

        # Add metadata
        output_mesh.metadata.update({
            "source": "triposf_decode",
            "pruning": pruning,
            "decode_time": decode_time,
            "num_latent_voxels": num_voxels,
            "output_vertices": len(output_mesh.vertices),
            "output_faces": len(output_mesh.faces),
            "restored_transform": transform_stats is not None,
        })

        # Preserve source metadata if available
        if "metadata" in latent and "source" in latent["metadata"]:
            output_mesh.metadata["original_source"] = latent["metadata"]["source"]

        return (output_mesh,)


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFDecode": TripoSFDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFDecode": "TripoSF Decode",
}
