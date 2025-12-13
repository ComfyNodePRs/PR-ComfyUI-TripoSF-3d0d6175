"""TripoSFPreprocess node for preparing meshes for TripoSF processing."""

import torch
import numpy as np
import trimesh
import open3d as o3d
from typing import Any, Dict

from .utils import (
    normalize_mesh_trimesh,
    save_temp_mesh,
    cleanup_temp_file,
)


class TripoSFPreprocess:
    """
    Prepare mesh for TripoSF processing.

    This node normalizes the mesh, creates sparse voxels, and samples
    points from the surface. The preprocessing parameters significantly
    affect quality vs VRAM tradeoff.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": ("TRIMESH", {
                    "tooltip": "Input mesh from GeometryPack"
                }),
            },
            "optional": {
                "resolution": ("INT", {
                    "default": 256,
                    "min": 64,
                    "max": 512,
                    "step": 64,
                    "tooltip": "Working voxel resolution (output is 4x this value)"
                }),
                "sample_points": ("INT", {
                    "default": 819200,
                    "min": 100000,
                    "max": 2000000,
                    "step": 100000,
                    "tooltip": "Number of surface points to sample (more = better quality, more VRAM)"
                }),
                "use_normals": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Include surface normals in point samples"
                }),
            }
        }

    RETURN_TYPES = ("TRIPOSF_DATA",)
    RETURN_NAMES = ("preprocessed",)
    OUTPUT_TOOLTIPS = ("Preprocessed data for TripoSF inference",)
    FUNCTION = "preprocess"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Prepare mesh for TripoSF processing: normalize, voxelize, and sample points."

    def preprocess(
        self,
        mesh: trimesh.Trimesh,
        resolution: int = 256,
        sample_points: int = 819200,
        use_normals: bool = True,
    ):
        """
        Preprocess mesh for TripoSF inference.

        Args:
            mesh: Input trimesh object
            resolution: Voxel grid resolution
            sample_points: Number of surface points to sample
            use_normals: Whether to include normals

        Returns:
            Tuple containing preprocessed data dict
        """
        print(f"[TripoSF] Preprocessing mesh: resolution={resolution}, points={sample_points}")

        # Normalize mesh to [-0.5, 0.5]
        normalized_mesh = normalize_mesh_trimesh(mesh)

        # Save to temp file for open3d processing
        temp_path = save_temp_mesh(normalized_mesh)

        try:
            # Load with open3d
            o3d_mesh = o3d.io.read_triangle_mesh(temp_path)

            # Prepare data
            sparse_voxels, points_sample = self._load_quantized_mesh(
                o3d_mesh,
                normalized_mesh,
                volume_resolution=resolution,
                use_normals=use_normals,
                pc_sample_number=sample_points,
            )

        finally:
            # Cleanup temp file
            cleanup_temp_file(temp_path)

        # Store original mesh info for metadata
        mesh_info = {
            "original_vertices": len(mesh.vertices),
            "original_faces": len(mesh.faces),
            "normalized_bounds": normalized_mesh.bounds.tolist(),
            "resolution": resolution,
            "sample_points": sample_points,
            "use_normals": use_normals,
        }

        preprocessed_data = {
            "sparse_voxels": sparse_voxels,
            "points_sample": points_sample,
            "resolution": resolution,
            "mesh_info": mesh_info,
        }

        print(f"[TripoSF] Preprocessing complete: {len(sparse_voxels)} voxels, {len(points_sample)} points")

        return (preprocessed_data,)

    def _load_quantized_mesh(
        self,
        o3d_mesh: o3d.geometry.TriangleMesh,
        trimesh_mesh: trimesh.Trimesh,
        volume_resolution: int = 256,
        use_normals: bool = True,
        pc_sample_number: int = 819200,
    ):
        """
        Create sparse voxels and point samples from mesh.

        This is adapted from TripoSF's load_quantized_mesh_original function.
        """
        # Cube dilation offsets for voxelization
        cube_dilate = np.array([
            [0, 0, 0],
            [0, 0, 1], [0, 1, 0], [0, 0, -1], [0, -1, 0],
            [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
            [1, 0, 0],
            [1, 0, 1], [1, 1, 0], [1, 0, -1], [1, -1, 0],
            [1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1],
            [-1, 0, 0],
            [-1, 0, 1], [-1, 1, 0], [-1, 0, -1], [-1, -1, 0],
            [-1, 1, 1], [-1, -1, 1], [-1, 1, -1], [-1, -1, -1],
        ]) / (volume_resolution * 4 - 1)

        # Clip vertices to valid range
        vertices = np.clip(np.asarray(o3d_mesh.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
        o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)

        # Create voxelization from mesh
        voxelization_mesh = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
            o3d_mesh,
            voxel_size=1.0 / volume_resolution,
            min_bound=[-0.5, -0.5, -0.5],
            max_bound=[0.5, 0.5, 0.5]
        )
        voxel_mesh = np.asarray([voxel.grid_index for voxel in voxelization_mesh.get_voxels()])

        # Sample points from surface using trimesh
        points_normals_sample = trimesh_mesh.sample(count=pc_sample_number, return_index=True)
        points_sample = points_normals_sample[0].astype(np.float32)

        # Create voxelization from dilated points
        dilated_points = np.clip(
            (points_sample[np.newaxis] + cube_dilate[..., np.newaxis, :]).reshape(-1, 3),
            -0.5 + 1e-6, 0.5 - 1e-6
        )

        voxelization_points = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(dilated_points)),
            voxel_size=1.0 / volume_resolution,
            min_bound=[-0.5, -0.5, -0.5],
            max_bound=[0.5, 0.5, 0.5]
        )
        voxel_points = np.asarray([voxel.grid_index for voxel in voxelization_points.get_voxels()])

        # Combine unique voxels
        voxels = torch.Tensor(np.unique(np.concatenate([voxel_mesh, voxel_points]), axis=0))

        # Add normals if requested
        if use_normals:
            o3d_mesh.compute_triangle_normals()
            normals_sample = np.asarray(o3d_mesh.triangle_normals)[points_normals_sample[1]].astype(np.float32)
            points_sample = torch.cat(
                (torch.Tensor(points_sample), torch.Tensor(normals_sample)),
                dim=-1
            )
        else:
            points_sample = torch.Tensor(points_sample)

        return voxels, points_sample


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFPreprocess": TripoSFPreprocess,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFPreprocess": "TripoSF Preprocess",
}
