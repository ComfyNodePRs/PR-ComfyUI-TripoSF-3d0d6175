"""TripoSFProcess node for running TripoSF inference."""

import time
import torch
import trimesh
from typing import Any, Dict

from .utils import tensors_to_trimesh


class TripoSFProcess:
    """
    Run TripoSF inference on preprocessed mesh data.

    This node takes the model and preprocessed data and produces
    a high-resolution reconstructed mesh.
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
                "pruning": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable for open surfaces (cloth, leaves, hair). Removes low-probability voxels to prevent floating artifacts when reconstructing non-watertight geometry."
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2**31 - 1,
                    "tooltip": "Random seed for inference"
                }),
            }
        }

    RETURN_TYPES = ("TRIMESH",)
    RETURN_NAMES = ("mesh",)
    OUTPUT_TOOLTIPS = ("Reconstructed high-resolution mesh",)
    FUNCTION = "process"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Run TripoSF inference to reconstruct high-resolution mesh."

    def process(
        self,
        model: Dict[str, Any],
        preprocessed: Dict[str, Any],
        pruning: bool = False,
        seed: int = 0,
    ):
        """
        Run TripoSF inference.

        Args:
            model: Model wrapper dict
            preprocessed: Preprocessed data dict
            pruning: Enable pruning for open surfaces
            seed: Random seed

        Returns:
            Tuple containing reconstructed trimesh
        """
        print(f"[TripoSF] Running inference (pruning={pruning}, seed={seed})")

        # Set seed
        if seed > 0:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

        # Extract model and config
        model_instance = model["model"]
        device = model["device"]
        dtype = model["dtype"]

        # Extract preprocessed data
        sparse_voxels = preprocessed["sparse_voxels"]
        points_sample = preprocessed["points_sample"]
        mesh_info = preprocessed["mesh_info"]

        # Move to device
        sparse_voxels = sparse_voxels.to(device)
        points_sample = points_sample.to(device)

        # Prepare sparse voxel coordinates with batch index
        # Format: [batch_idx, x, y, z]
        sparse_voxels_sp = torch.cat(
            [torch.zeros_like(sparse_voxels[..., :1]), sparse_voxels],
            dim=-1
        ).int()

        # Update pruning config
        original_pruning = model_instance.cfg.pruning
        model_instance.cfg.pruning = pruning

        try:
            # Run inference
            print(f"[TripoSF] Running model forward pass...")
            start_time = time.time()

            with torch.cuda.amp.autocast(dtype=dtype):
                mesh_result = model_instance(points_sample[None], sparse_voxels_sp)[0]

            inference_time = time.time() - start_time
            print(f"[TripoSF] Inference completed in {inference_time:.2f}s")

        finally:
            # Restore original pruning setting
            model_instance.cfg.pruning = original_pruning

        # Extract vertices and faces from result
        vertices = mesh_result.vertices
        faces = mesh_result.faces

        # Convert to trimesh
        output_mesh = tensors_to_trimesh(
            vertices,
            faces,
            metadata={
                "source": "triposf",
                "pruning": pruning,
                "seed": seed,
                "inference_time": inference_time,
                "input_info": mesh_info,
                "output_vertices": len(vertices) if hasattr(vertices, '__len__') else vertices.shape[0],
                "output_faces": len(faces) if hasattr(faces, '__len__') else faces.shape[0],
            }
        )

        print(f"[TripoSF] Output mesh: {len(output_mesh.vertices)} vertices, {len(output_mesh.faces)} faces")

        return (output_mesh,)


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFProcess": TripoSFProcess,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFProcess": "TripoSF Process",
}
