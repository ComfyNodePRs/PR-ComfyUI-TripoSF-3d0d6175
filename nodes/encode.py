"""TripoSFEncode node for encoding mesh to latent space."""

import time
import torch
import numpy as np
import trimesh
import open3d as o3d
from typing import Any, Dict

from triposf.modules import sparse as sp

from .utils import (
    normalize_mesh_trimesh,
    normalize_points,
    is_pointcloud,
    save_temp_mesh,
    cleanup_temp_file,
)

# Hardcoded model parameters (model only works at these values)
RESOLUTION = 256  # Internal voxel grid resolution
OUTPUT_RESOLUTION = 1024  # Output mesh resolution (RESOLUTION * 4)


class TripoSFEncode:
    """
    Encode mesh or pointcloud to TripoSF latent space.

    This node preprocesses the input (normalize, voxelize, sample points)
    and then runs the encoder to produce a latent representation.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("TRIPOSF_MODEL", {
                    "tooltip": "TripoSF model from (Down)Load TripoSF Model node"
                }),
                "mesh": ("TRIMESH", {
                    "tooltip": "Input mesh or pointcloud from GeometryPack"
                }),
            },
            "optional": {
                "sample_points": ("INT", {
                    "default": 819200,
                    "min": 100000,
                    "max": 2000000,
                    "step": 100000,
                    "tooltip": "Number of surface points to sample from mesh (ignored for pointcloud input)"
                }),
                "sample_posterior": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "If True, sample from posterior distribution. If False, use mode (deterministic)."
                }),
            }
        }

    RETURN_TYPES = ("TRIPOSF_LATENT", "TRIPOSF_TRANSFORM_STATS")
    RETURN_NAMES = ("latent", "transform_stats")
    OUTPUT_TOOLTIPS = (
        "Latent representation for decoding or manipulation",
        "Transform stats for restoring original scale/position",
    )
    FUNCTION = "encode"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Encode mesh or pointcloud to TripoSF latent space."

    def encode(
        self,
        model: Dict[str, Any],
        mesh,
        sample_points: int = 819200,
        sample_posterior: bool = True,
    ):
        """
        Preprocess and encode mesh/pointcloud to latent space.

        Args:
            model: Model wrapper dict from load_model
            mesh: Input trimesh.Trimesh or trimesh.PointCloud object
            sample_points: Number of surface points to sample (for meshes)
            sample_posterior: Whether to sample from posterior or use mode

        Returns:
            Tuple containing (TRIPOSF_LATENT dict, transform_stats dict)
        """
        # Detect if input is a pointcloud
        input_is_pointcloud = is_pointcloud(mesh)

        # Validate pointcloud has normals
        if input_is_pointcloud:
            if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
                raise ValueError("Pointcloud input requires normals. Use AddNormalsToPointCloud node first.")

        print(f"[TripoSF] Encoding {'pointcloud' if input_is_pointcloud else 'mesh'} (sample_posterior={sample_posterior})")

        # Preprocess
        if input_is_pointcloud:
            sparse_voxels, points_sample, transform_stats, mesh_info = self._preprocess_pointcloud(
                mesh,
                volume_resolution=RESOLUTION,
            )
        else:
            sparse_voxels, points_sample, transform_stats, mesh_info = self._preprocess_mesh(
                mesh,
                volume_resolution=RESOLUTION,
                pc_sample_number=sample_points,
            )

        print(f"[TripoSF] Preprocessing complete: {len(sparse_voxels)} voxels, {len(points_sample)} points")

        # Get model components
        model_instance = model["model"]
        device = model["device"]
        dtype = model["dtype"]

        # Move to device
        sparse_voxels = sparse_voxels.to(device)
        points_sample = points_sample.to(device)

        # Prepare voxel coords with batch index: [batch_idx, x, y, z]
        sparse_voxels_sp = torch.cat(
            [torch.zeros_like(sparse_voxels[..., :1]), sparse_voxels],
            dim=-1
        ).int()

        print(f"[TripoSF] Encoding to latent space...")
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

        return (latent_output, transform_stats)

    def _preprocess_pointcloud(
        self,
        pointcloud,
        volume_resolution: int = 256,
    ):
        """
        Preprocess a pointcloud for TripoSF inference.

        Args:
            pointcloud: trimesh.PointCloud object with normals
            volume_resolution: Voxel grid resolution

        Returns:
            Tuple of (sparse_voxels, points_sample, transform_stats, mesh_info)
        """
        # Get points and normals from pointcloud
        points = np.asarray(pointcloud.vertices).astype(np.float32)
        normals = np.asarray(pointcloud.vertex_normals).astype(np.float32)

        num_input_points = len(points)
        print(f"[TripoSF] Preprocessing pointcloud: {num_input_points} points")

        # Check if already normalized (from NormalizeToBBox node)
        if hasattr(pointcloud, 'metadata') and pointcloud.metadata.get('normalized', False):
            print(f"[TripoSF] Using pre-normalized points")
        else:
            print(f"[TripoSF] Normalizing points to [-0.5, 0.5]")
            points = normalize_points(points)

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

        # Create voxelization from dilated points
        dilated_points = np.clip(
            (points[np.newaxis] + cube_dilate[..., np.newaxis, :]).reshape(-1, 3),
            -0.5 + 1e-6, 0.5 - 1e-6
        )

        voxelization_points = o3d.geometry.VoxelGrid.create_from_point_cloud_within_bounds(
            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(dilated_points)),
            voxel_size=1.0 / volume_resolution,
            min_bound=[-0.5, -0.5, -0.5],
            max_bound=[0.5, 0.5, 0.5]
        )
        voxels = torch.Tensor(
            np.asarray([voxel.grid_index for voxel in voxelization_points.get_voxels()])
        )

        # Combine points and normals
        points_tensor = torch.cat(
            (torch.Tensor(points), torch.Tensor(normals)),
            dim=-1
        )

        # Transform stats (identity for pointcloud)
        transform_stats = {"center": [0.0, 0.0, 0.0], "scale": 1.0}

        # Mesh info
        mesh_info = {
            "original_vertices": num_input_points,
            "original_faces": 0,
            "normalized_bounds": None,
            "output_resolution": OUTPUT_RESOLUTION,
            "resolution": volume_resolution,
            "input_type": "pointcloud",
        }

        return voxels, points_tensor, transform_stats, mesh_info

    def _preprocess_mesh(
        self,
        mesh: trimesh.Trimesh,
        volume_resolution: int = 256,
        pc_sample_number: int = 819200,
    ):
        """
        Preprocess a mesh for TripoSF inference.

        Args:
            mesh: trimesh.Trimesh object
            volume_resolution: Voxel grid resolution
            pc_sample_number: Number of surface points to sample

        Returns:
            Tuple of (sparse_voxels, points_sample, transform_stats, mesh_info)
        """
        print(f"[TripoSF] Preprocessing mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

        # Normalize mesh to [-0.5, 0.5] and get transform stats
        normalized_mesh, transform_stats = normalize_mesh_trimesh(mesh)

        # Save to temp file for open3d processing
        temp_path = save_temp_mesh(normalized_mesh)

        try:
            # Load with open3d
            o3d_mesh = o3d.io.read_triangle_mesh(temp_path)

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
            points_normals_sample = normalized_mesh.sample(count=pc_sample_number, return_index=True)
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

            # Compute normals
            o3d_mesh.compute_triangle_normals()
            normals_sample = np.asarray(o3d_mesh.triangle_normals)[points_normals_sample[1]].astype(np.float32)
            points_sample = torch.cat(
                (torch.Tensor(points_sample), torch.Tensor(normals_sample)),
                dim=-1
            )

        finally:
            # Cleanup temp file
            cleanup_temp_file(temp_path)

        # Mesh info
        mesh_info = {
            "original_vertices": len(mesh.vertices),
            "original_faces": len(mesh.faces),
            "normalized_bounds": normalized_mesh.bounds.tolist(),
            "output_resolution": OUTPUT_RESOLUTION,
            "resolution": volume_resolution,
            "input_type": "mesh",
        }

        return voxels, points_sample, transform_stats, mesh_info


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFEncode": TripoSFEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFEncode": "TripoSF Encode",
}
