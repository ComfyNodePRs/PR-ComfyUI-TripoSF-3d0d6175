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
    # TripoSF is vendored inside ComfyUI-TripoSF
    triposf_path = Path(__file__).parent.parent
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


def normalize_mesh_trimesh(mesh: trimesh.Trimesh) -> Tuple[trimesh.Trimesh, Dict[str, Any]]:
    """
    Normalize a trimesh to fit in [-0.5, 0.5] bounding box.

    Args:
        mesh: Input trimesh

    Returns:
        Tuple of (normalized trimesh copy, transform_stats dict)
        transform_stats contains 'center' and 'scale' for reversing the transform
    """
    # Make a copy to avoid modifying original
    mesh = mesh.copy()

    # Center the mesh
    center = mesh.bounding_box.centroid.copy()
    mesh.apply_translation(-center)

    # Scale to fit in [-0.5, 0.5]
    scale = max(mesh.bounding_box.extents)
    mesh.apply_scale(1.0 / scale)  # 2.0/scale*0.5 = 1.0/scale

    # Store transform stats for later reversal
    transform_stats = {
        "center": center.tolist(),
        "scale": float(scale),
    }

    return mesh, transform_stats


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


def normalize_points(points: np.ndarray) -> np.ndarray:
    """
    Normalize point cloud to fit in [-0.5, 0.5] bounding box.

    Args:
        points: Nx3 numpy array of point coordinates

    Returns:
        Normalized points (copy)
    """
    points = points.copy()

    # Center the points
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    points = points - center

    # Scale to fit in [-0.5, 0.5]
    scale = np.max(np.abs(points)) * 2
    if scale > 0:
        points = points / scale * 0.5

    # Clip to valid range
    points = np.clip(points, -0.5 + 1e-6, 0.5 - 1e-6)

    return points


def estimate_normals_open3d(points: np.ndarray, k_neighbors: int = 30) -> np.ndarray:
    """
    Estimate normals for a point cloud using open3d PCA.

    Args:
        points: Nx3 numpy array of point coordinates
        k_neighbors: Number of neighbors for normal estimation

    Returns:
        Nx3 numpy array of estimated normals
    """
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k_neighbors)
    )
    # Orient normals consistently
    pcd.orient_normals_consistent_tangent_plane(k=k_neighbors)

    return np.asarray(pcd.normals).astype(np.float32)


def is_pointcloud(geometry) -> bool:
    """
    Check if a trimesh geometry is a point cloud (no faces).

    Args:
        geometry: trimesh.Trimesh or trimesh.PointCloud

    Returns:
        True if pointcloud, False if mesh
    """
    if hasattr(geometry, 'faces'):
        faces = geometry.faces
        if faces is None:
            return True
        if hasattr(faces, '__len__') and len(faces) == 0:
            return True
        return False
    return True
