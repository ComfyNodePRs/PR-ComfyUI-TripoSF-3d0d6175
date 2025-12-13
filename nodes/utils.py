"""Utility functions for ComfyUI-TripoSF nodes."""

import os
import sys
import torch
import numpy as np
import trimesh
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import folder_paths


# Global model cache to avoid reloading models
_MODEL_CACHE: Dict[str, Any] = {}


def get_triposf_path() -> Path:
    """
    Get the path to the TripoSF source code.

    Returns:
        Path to TripoSF directory
    """
    # TripoSF is at the same level as ComfyUI-TripoSF
    triposf_path = Path(__file__).parent.parent.parent / "TripoSF"
    return triposf_path


def get_triposf_models_path() -> Path:
    """
    Get the path to TripoSF models directory within ComfyUI models folder.

    Returns:
        Path to ComfyUI/models/triposf/
    """
    models_dir = Path(folder_paths.models_dir) / "triposf"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def setup_triposf_imports():
    """
    Add TripoSF to Python path for imports.
    """
    triposf_path = get_triposf_path()
    if str(triposf_path) not in sys.path:
        sys.path.insert(0, str(triposf_path))


def get_device() -> torch.device:
    """
    Get the appropriate torch device.

    Returns:
        torch.device (cuda if available, else cpu)
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    """
    Get torch dtype from string.

    Args:
        dtype_str: One of "auto", "bfloat16", "float16", "float32"
        device: Target device

    Returns:
        torch.dtype
    """
    if dtype_str == "auto":
        if device.type == "cuda":
            # Use bfloat16 on Ampere+ GPUs, float16 on older
            if torch.cuda.get_device_capability()[0] >= 8:
                return torch.bfloat16
            return torch.float16
        return torch.float32

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return dtype_map.get(dtype_str, torch.float32)


def trimesh_to_tensors(mesh: trimesh.Trimesh) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert trimesh.Trimesh to vertex and face tensors.

    Args:
        mesh: Input trimesh object

    Returns:
        Tuple of (vertices tensor, faces tensor)
    """
    vertices = torch.tensor(np.array(mesh.vertices), dtype=torch.float32)
    faces = torch.tensor(np.array(mesh.faces), dtype=torch.long)
    return vertices, faces


def tensors_to_trimesh(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    metadata: Optional[Dict[str, Any]] = None
) -> trimesh.Trimesh:
    """
    Convert vertex and face tensors to trimesh.Trimesh.

    Args:
        vertices: Vertex tensor
        faces: Face tensor
        metadata: Optional metadata dict to attach

    Returns:
        trimesh.Trimesh object
    """
    # Convert to numpy
    if isinstance(vertices, torch.Tensor):
        vertices = vertices.detach().cpu().numpy()
    if isinstance(faces, torch.Tensor):
        faces = faces.detach().cpu().numpy()

    # Create trimesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    # Attach metadata
    if metadata:
        mesh.metadata.update(metadata)

    return mesh


def normalize_mesh_trimesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Normalize a trimesh to fit in [-0.5, 0.5] bounding box.

    Args:
        mesh: Input trimesh

    Returns:
        Normalized trimesh (copy)
    """
    # Make a copy to avoid modifying original
    mesh = mesh.copy()

    # Center the mesh
    center = mesh.bounding_box.centroid
    mesh.apply_translation(-center)

    # Scale to fit in [-0.5, 0.5]
    scale = max(mesh.bounding_box.extents)
    mesh.apply_scale(2.0 / scale * 0.5)

    return mesh


def save_temp_mesh(mesh: trimesh.Trimesh, prefix: str = "triposf_temp") -> str:
    """
    Save mesh to a temporary file for processing.

    Args:
        mesh: Trimesh to save
        prefix: Filename prefix

    Returns:
        Path to saved file
    """
    import tempfile

    # Create temp file
    fd, path = tempfile.mkstemp(suffix=".obj", prefix=prefix)
    os.close(fd)

    # Export mesh
    mesh.export(path)

    return path


def cleanup_temp_file(path: str):
    """
    Remove a temporary file.

    Args:
        path: Path to file
    """
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass  # Ignore cleanup errors
