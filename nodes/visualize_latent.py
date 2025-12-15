"""TripoSFVisualizeLatent node for visualizing latent space as colored point cloud."""

import numpy as np
import trimesh
from typing import Any, Dict

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class TripoSFVisualizeLatent:
    """
    Visualize TripoSF latent representation as a colored point cloud.

    Outputs voxel positions colored by the selected feature channel,
    compatible with GeometryPack's PreviewMeshVTK for visualization.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("TRIPOSF_LATENT", {
                    "tooltip": "Latent representation from TripoSF Encode node"
                }),
                "feature_channel": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 7,
                    "tooltip": "Which latent dimension to visualize (0-7)"
                }),
            },
            "optional": {
                "colormap": (["viridis", "plasma", "coolwarm", "RdBu", "turbo", "magma", "inferno"], {
                    "default": "viridis",
                    "tooltip": "Colormap for visualizing feature values"
                }),
                "normalize_coords": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Normalize voxel coordinates to [-0.5, 0.5] range"
                }),
            }
        }

    RETURN_TYPES = ("TRIMESH",)
    RETURN_NAMES = ("point_cloud",)
    OUTPUT_TOOLTIPS = ("Point cloud colored by latent feature values",)
    FUNCTION = "visualize"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Visualize latent space as colored point cloud. Select feature channel 0-7 to view different latent dimensions."

    def visualize(
        self,
        latent: Dict[str, Any],
        feature_channel: int = 0,
        colormap: str = "viridis",
        normalize_coords: bool = True,
    ):
        """
        Visualize latent as colored point cloud.

        Args:
            latent: Latent representation dict
            feature_channel: Which channel (0-7) to visualize
            colormap: Matplotlib colormap name
            normalize_coords: Whether to normalize coordinates

        Returns:
            Tuple containing trimesh.PointCloud with vertex colors
        """
        # Get data from latent dict
        coords = latent["coords"].numpy()  # (N, 4) with batch index
        feats = latent["feats"].numpy()    # (N, latent_channels)
        resolution = latent["resolution"]

        num_voxels = coords.shape[0]
        num_channels = feats.shape[1]

        # Validate feature channel
        if feature_channel >= num_channels:
            print(f"[TripoSF] Warning: feature_channel {feature_channel} >= {num_channels}, using channel 0")
            feature_channel = 0

        print(f"[TripoSF] Visualizing latent: {num_voxels} voxels, channel {feature_channel}/{num_channels-1}")

        # Extract XYZ (skip batch index at column 0)
        xyz = coords[:, 1:4].astype(np.float32)  # (N, 3)

        # Normalize coordinates if requested
        if normalize_coords:
            # Convert voxel indices to normalized coordinates [-0.5, 0.5]
            xyz_normalized = (xyz / resolution) - 0.5
        else:
            xyz_normalized = xyz

        # Get selected feature channel
        feature_values = feats[:, feature_channel]

        # Compute statistics
        vmin, vmax = float(feature_values.min()), float(feature_values.max())
        vmean = float(feature_values.mean())
        vstd = float(feature_values.std())

        print(f"[TripoSF] Feature channel {feature_channel}: range [{vmin:.3f}, {vmax:.3f}], mean={vmean:.3f}, std={vstd:.3f}")

        # Normalize to [0, 1] for colormap
        if vmax - vmin > 1e-6:
            normalized = (feature_values - vmin) / (vmax - vmin)
        else:
            normalized = np.zeros_like(feature_values) + 0.5

        # Apply colormap
        colors_uint8 = self._apply_colormap(normalized, colormap)

        # Create point cloud with colors
        point_cloud = trimesh.PointCloud(
            vertices=xyz_normalized,
            colors=colors_uint8
        )

        # IMPORTANT: Also store as vertex_attributes for VTK scalar field visualization
        # Convert PointCloud to Trimesh (with no faces) to support vertex_attributes
        point_cloud_mesh = trimesh.Trimesh(
            vertices=xyz_normalized,
            faces=[],  # No faces - it's a point cloud
            process=False
        )
        point_cloud_mesh.visual.vertex_colors = colors_uint8

        # Store the raw feature values as vertex attributes for VTK field visualization
        point_cloud_mesh.vertex_attributes[f'latent_ch{feature_channel}'] = feature_values.astype(np.float32)

        # Also store all channels if user wants to switch in VTK viewer
        for ch in range(num_channels):
            ch_values = feats[:, ch].astype(np.float32)
            point_cloud_mesh.vertex_attributes[f'latent_ch{ch}'] = ch_values

        # Add comprehensive metadata
        point_cloud_mesh.metadata.update({
            'latent_visualization': True,
            'feature_channel': feature_channel,
            'num_channels': num_channels,
            'feature_range': (vmin, vmax),
            'feature_mean': vmean,
            'feature_std': vstd,
            'num_voxels': num_voxels,
            'resolution': resolution,
            'colormap': colormap,
            'normalized_coords': normalize_coords,
        })

        # Copy over source metadata if available
        if "metadata" in latent:
            point_cloud_mesh.metadata['latent_metadata'] = latent["metadata"]

        return (point_cloud_mesh,)

    def _apply_colormap(self, normalized: np.ndarray, colormap: str) -> np.ndarray:
        """
        Apply colormap to normalized values.

        Args:
            normalized: Values in [0, 1] range
            colormap: Colormap name

        Returns:
            RGBA colors as uint8 (N, 4)
        """
        if MATPLOTLIB_AVAILABLE:
            cmap = plt.get_cmap(colormap)
            colors = cmap(normalized)  # (N, 4) RGBA float
            colors_uint8 = (colors * 255).astype(np.uint8)
        else:
            # Fallback: simple grayscale if matplotlib not available
            print("[TripoSF] Warning: matplotlib not available, using grayscale")
            gray = (normalized * 255).astype(np.uint8)
            colors_uint8 = np.stack([gray, gray, gray, np.full_like(gray, 255)], axis=-1)

        return colors_uint8


class TripoSFLatentInfo:
    """
    Output information about a TripoSF latent representation.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("TRIPOSF_LATENT", {
                    "tooltip": "Latent representation from TripoSF Encode node"
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("info",)
    OUTPUT_TOOLTIPS = ("Text information about the latent",)
    FUNCTION = "get_info"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Get information about a TripoSF latent representation."

    def get_info(self, latent: Dict[str, Any]):
        """
        Get information string about the latent.

        Args:
            latent: Latent representation dict

        Returns:
            Tuple containing info string
        """
        coords = latent["coords"]
        feats = latent["feats"]
        resolution = latent["resolution"]
        metadata = latent.get("metadata", {})

        num_voxels = coords.shape[0]
        num_channels = feats.shape[1]

        # Compute per-channel statistics
        channel_stats = []
        for i in range(num_channels):
            ch_vals = feats[:, i].numpy()
            channel_stats.append({
                'min': float(ch_vals.min()),
                'max': float(ch_vals.max()),
                'mean': float(ch_vals.mean()),
                'std': float(ch_vals.std()),
            })

        # Build info string
        lines = [
            "=== TripoSF Latent Info ===",
            f"",
            f"Voxels: {num_voxels:,}",
            f"Latent Channels: {num_channels}",
            f"Resolution: {resolution}",
            f"",
            "Per-Channel Statistics:",
        ]

        for i, stats in enumerate(channel_stats):
            lines.append(f"  Ch {i}: [{stats['min']:.3f}, {stats['max']:.3f}] mean={stats['mean']:.3f} std={stats['std']:.3f}")

        if metadata:
            lines.append("")
            lines.append("Metadata:")
            for key, value in metadata.items():
                lines.append(f"  {key}: {value}")

        info_str = "\n".join(lines)
        print(info_str)

        return (info_str,)


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFVisualizeLatent": TripoSFVisualizeLatent,
    "TripoSFLatentInfo": TripoSFLatentInfo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFVisualizeLatent": "TripoSF Visualize Latent",
    "TripoSFLatentInfo": "TripoSF Latent Info",
}
