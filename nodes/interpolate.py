"""TripoSFInterpolateLatent node for interpolating between latent representations."""

import time
import torch
import numpy as np
from typing import Any, Dict, List
from comfy.utils import ProgressBar

from triposf.modules import sparse as sp

# Check for POT (Python Optimal Transport)
try:
    import ot
    POT_AVAILABLE = True
except ImportError:
    POT_AVAILABLE = False

# Check for geomloss (GPU-accelerated OT)
try:
    from geomloss import SamplesLoss
    GEOMLOSS_AVAILABLE = True
except ImportError:
    GEOMLOSS_AVAILABLE = False


class TripoSFInterpolateLatent:
    """
    Interpolate between two TripoSF latent representations using optimal transport.

    This node uses optimal transport algorithms to find geometric correspondences
    between sparse voxel embeddings, enabling smooth morphing between different 3D shapes.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_a": ("TRIPOSF_LATENT", {
                    "tooltip": "Source latent from TripoSF Encode"
                }),
                "latent_b": ("TRIPOSF_LATENT", {
                    "tooltip": "Target latent from TripoSF Encode"
                }),
            },
            "optional": {
                "method": (["geomloss", "geomloss_feat", "sinkhorn", "emd", "partial", "sliced", "linear"], {
                    "default": "geomloss_feat",
                    "tooltip": "OT method: geomloss_feat (spatial+feature matching, best), geomloss (spatial only), sinkhorn/emd/partial/sliced (POT), linear (same topology)"
                }),
                "epsilon": ("FLOAT", {
                    "default": 0.01,
                    "min": 0.001,
                    "max": 0.1,
                    "step": 0.005,
                    "tooltip": "Regularization (smaller = sharper matching but slower)"
                }),
                "feature_weight": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                    "tooltip": "Feature similarity weight for geomloss_feat (0=spatial only, 1=features only, 0.5=balanced)"
                }),
                "t_value": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Interpolation position: 0.0 = source, 0.5 = middle, 1.0 = target"
                }),
            }
        }

    RETURN_TYPES = ("TRIPOSF_LATENT",)
    RETURN_NAMES = ("interpolated_latent",)
    OUTPUT_TOOLTIPS = ("Batch of interpolated latents for decoding",)
    FUNCTION = "interpolate"
    CATEGORY = "TripoSF"
    DESCRIPTION = "Interpolate between two TripoSF latents using optimal transport for smooth morphing."

    def interpolate(
        self,
        latent_a: Dict[str, Any],
        latent_b: Dict[str, Any],
        method: str = "geomloss",
        epsilon: float = 0.01,
        feature_weight: float = 0.5,
        t_value: float = 0.5,
    ):
        """
        Interpolate between two latent representations.

        Args:
            latent_a: Source latent dict from TripoSFEncode
            latent_b: Target latent dict from TripoSFEncode
            method: OT algorithm to use
            epsilon: Regularization for sinkhorn/geomloss
            feature_weight: Weight for feature similarity (0=spatial only, 1=features only)
            t_value: Interpolation position (0=source, 0.5=middle, 1=target)

        Returns:
            Tuple containing interpolated TRIPOSF_LATENT dict
        """
        # geomloss method uses GPU-batched softmax (no extra library needed)
        if method not in ["linear", "geomloss", "geomloss_feat"] and not POT_AVAILABLE:
            raise ImportError(
                f"POT library required for '{method}' method. "
                "Install with: pip install POT"
            )

        device = latent_a["device"]
        dtype = latent_a["dtype"]
        resolution = latent_a["resolution"]

        # Extract coordinates (exclude batch idx) and features
        coords_a = latent_a["coords"][:, 1:4].float()  # (N, 3)
        coords_b = latent_b["coords"][:, 1:4].float()  # (M, 3)
        feats_a = latent_a["feats"].float()  # (N, C)
        feats_b = latent_b["feats"].float()  # (M, C)

        N, M = len(coords_a), len(coords_b)
        C = feats_a.shape[1]

        print(f"[TripoSF] Interpolating: {N} -> {M} voxels, t={t_value}, method={method}")
        start_time = time.time()

        # Handle edge cases: return source or target directly
        if t_value == 0.0:
            print(f"[TripoSF] t=0.0, returning source latent directly")
            return (latent_a,)
        elif t_value == 1.0:
            print(f"[TripoSF] t=1.0, returning target latent directly")
            return (latent_b,)

        # Normalize coordinates to [0, 1] for numerical stability
        coords_a_norm = coords_a / resolution
        coords_b_norm = coords_b / resolution

        # Compute interpolated frame at t_value
        t = t_value
        if method == "linear":
            # Linear requires same voxel count - just lerp features
            if N != M:
                raise ValueError(
                    f"Linear method requires same voxel count. Got {N} vs {M}. "
                    "Use 'geomloss' or 'sliced' instead."
                )
            interp_coords = (1 - t) * coords_a + t * coords_b
            interp_feats = (1 - t) * feats_a + t * feats_b
        elif method == "geomloss":
            # GPU-batched soft correspondences
            target_coords_geo, target_feats_geo = self._geomloss_correspondences(
                coords_a_norm, coords_b_norm, feats_a, feats_b, epsilon, device
            )
            interp_coords = (1 - t) * coords_a + t * (target_coords_geo * resolution)
            interp_feats = (1 - t) * feats_a + t * target_feats_geo
        elif method == "geomloss_feat":
            # GPU-batched soft correspondences (spatial + feature weighted)
            target_coords_geo, target_feats_geo = self._geomloss_feat_correspondences(
                coords_a_norm, coords_b_norm, feats_a, feats_b,
                epsilon, feature_weight, device
            )
            interp_coords = (1 - t) * coords_a + t * (target_coords_geo * resolution)
            interp_feats = (1 - t) * feats_a + t * target_feats_geo
        else:
            # POT-based methods (sinkhorn, emd, partial, sliced)
            T = self._compute_transport(
                coords_a_norm, coords_b_norm, method, epsilon
            )
            interp_coords, interp_feats = self._interpolate_with_transport(
                coords_a_norm, coords_b_norm,
                feats_a, feats_b,
                T, t, resolution
            )

        # Quantize coordinates to discrete grid
        interp_coords_discrete = interp_coords.round().long()
        interp_coords_discrete = interp_coords_discrete.clamp(0, resolution - 1)

        # Merge duplicate voxels
        interp_coords_discrete, interp_feats = self._merge_duplicates(
            interp_coords_discrete, interp_feats, resolution
        )

        # Add batch index (single frame, batch=0)
        batch_idx = torch.full(
            (len(interp_coords_discrete), 1),
            0,
            dtype=torch.int32,
            device=interp_coords_discrete.device
        )
        final_coords = torch.cat([batch_idx, interp_coords_discrete.int()], dim=1)
        final_feats = interp_feats.float()  # Use float32 for compatibility

        # Move to device
        final_coords = final_coords.to(device)
        final_feats = final_feats.to(device)

        # Create SparseTensor
        sparse_tensor = sp.SparseTensor(feats=final_feats, coords=final_coords)

        elapsed = time.time() - start_time
        print(f"[TripoSF] Interpolation completed in {elapsed:.2f}s")
        print(f"[TripoSF] Output: {len(final_coords)} voxels at t={t_value}")

        # Package output
        output = {
            "sparse_tensor": sparse_tensor,
            "coords": final_coords.cpu(),
            "feats": final_feats.cpu(),
            "resolution": resolution,
            "posterior": None,  # Interpolated latent has no posterior
            "device": device,
            "dtype": torch.float32,  # Use float32 for compatibility
            "metadata": {
                "interpolation_method": method,
                "t_value": t_value,
                "epsilon": epsilon,
                "feature_weight": feature_weight if method == "geomloss_feat" else None,
                "source_voxels": N,
                "target_voxels": M,
                "interpolation_time": elapsed,
            }
        }

        return (output,)

    def _compute_transport(
        self,
        coords_a: torch.Tensor,
        coords_b: torch.Tensor,
        method: str,
        epsilon: float,
    ) -> torch.Tensor:
        """Compute optimal transport plan between source and target."""
        # Compute cost matrix (Euclidean distance)
        C = torch.cdist(coords_a, coords_b, p=2)

        N, M = C.shape

        # Uniform marginals
        a = np.ones(N) / N
        b = np.ones(M) / M

        # Convert cost to numpy for POT
        C_np = C.cpu().numpy()

        print(f"[TripoSF] Computing OT ({method})...")

        if method == "sinkhorn":
            # Sinkhorn with progress bar (inline implementation)
            numItermax = 1000
            stopThr = 1e-9
            pbar = ProgressBar(numItermax)

            K = np.exp(-C_np / epsilon)
            u = np.ones(N) / N

            for i in range(numItermax):
                v = b / (K.T @ u + 1e-300)
                u = a / (K @ v + 1e-300)

                if i % 100 == 0:
                    pbar.update_absolute(i)
                    # Check convergence
                    err = np.abs(u * (K @ v) - a).sum()
                    if err < stopThr:
                        break

            pbar.update_absolute(numItermax)
            T = np.outer(u, v) * K
        elif method == "emd":
            T = ot.emd(a, b, C_np)
        elif method == "partial":
            # Allow 20% mass destruction for very different shapes
            T = ot.partial.partial_wasserstein(a, b, C_np, m=0.8)
        elif method == "sliced":
            # Sliced Wasserstein doesn't give transport plan directly
            # Approximate by sorting along random projections
            T = self._sliced_transport(coords_a.cpu().numpy(), coords_b.cpu().numpy())
        else:
            raise ValueError(f"Unknown method: {method}")

        return torch.from_numpy(T.astype(np.float32)).to(coords_a.device)

    def _sliced_transport(
        self,
        coords_a: np.ndarray,
        coords_b: np.ndarray,
        n_projections: int = 50
    ) -> np.ndarray:
        """
        Approximate transport plan using sliced Wasserstein.
        Projects to 1D along random directions and averages.
        """
        N, M = len(coords_a), len(coords_b)
        T = np.zeros((N, M))

        for _ in range(n_projections):
            # Random direction
            direction = np.random.randn(3)
            direction /= np.linalg.norm(direction)

            # Project points
            proj_a = coords_a @ direction
            proj_b = coords_b @ direction

            # Sort indices
            sort_a = np.argsort(proj_a)
            sort_b = np.argsort(proj_b)

            # Create 1D transport (simple matching by rank)
            # Interpolate indices for different sizes
            if N == M:
                for i in range(N):
                    T[sort_a[i], sort_b[i]] += 1.0 / n_projections / N
            else:
                # Map indices proportionally
                for i in range(N):
                    j = int(i * M / N)
                    j = min(j, M - 1)
                    T[sort_a[i], sort_b[j]] += 1.0 / n_projections / N

        return T

    def _geomloss_correspondences(
        self,
        coords_a: torch.Tensor,
        coords_b: torch.Tensor,
        feats_a: torch.Tensor,
        feats_b: torch.Tensor,
        epsilon: float,
        device: str,
        batch_size: int = 2000,
    ) -> tuple:
        """
        Compute soft correspondences using GPU-batched softmax (memory efficient).
        Returns target coords and features for each source point.
        """
        N = len(coords_a)
        M = len(coords_b)

        # Move to GPU
        coords_a_gpu = coords_a.to(device)
        coords_b_gpu = coords_b.to(device)
        feats_b_gpu = feats_b.to(device)

        target_coords_list = []
        target_feats_list = []

        pbar = ProgressBar(N)
        print(f"[TripoSF] Computing geomloss correspondences (batched, GPU)...")

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            x_batch = coords_a_gpu[start:end]  # (B, 3)

            # Compute squared distances for this batch: (B, M)
            dist_sq = torch.cdist(x_batch, coords_b_gpu, p=2).pow(2)

            # Softmax weights: exp(-dist_sq / epsilon) normalized
            weights = torch.softmax(-dist_sq / epsilon, dim=1)  # (B, M)

            # Weighted target coordinates and features
            target_coords_batch = weights @ coords_b_gpu  # (B, 3)
            target_feats_batch = weights @ feats_b_gpu    # (B, C)

            target_coords_list.append(target_coords_batch.cpu())
            target_feats_list.append(target_feats_batch.cpu())

            pbar.update_absolute(end)

        target_coords = torch.cat(target_coords_list, dim=0)
        target_feats = torch.cat(target_feats_list, dim=0)

        return target_coords, target_feats

    def _geomloss_feat_correspondences(
        self,
        coords_a: torch.Tensor,
        coords_b: torch.Tensor,
        feats_a: torch.Tensor,
        feats_b: torch.Tensor,
        epsilon: float,
        feature_weight: float,
        device: str,
        batch_size: int = 2000,
    ) -> tuple:
        """
        Compute soft correspondences using combined spatial + feature distance.

        Uses weighted combination:
        - feature_weight = 0.0: Pure spatial (same as _geomloss_correspondences)
        - feature_weight = 0.5: Balanced spatial + feature matching
        - feature_weight = 1.0: Pure feature matching

        Args:
            coords_a: Source coordinates, normalized [0,1], shape (N, 3)
            coords_b: Target coordinates, normalized [0,1], shape (M, 3)
            feats_a: Source features, shape (N, C)
            feats_b: Target features, shape (M, C)
            epsilon: Regularization parameter for softmax
            feature_weight: Blend weight (0=spatial, 1=features)
            device: Compute device
            batch_size: Batch size for memory efficiency

        Returns:
            Tuple of (target_coords, target_feats)
        """
        N = len(coords_a)
        M = len(coords_b)

        # Move to GPU
        coords_a_gpu = coords_a.to(device)
        coords_b_gpu = coords_b.to(device)
        feats_a_gpu = feats_a.to(device)
        feats_b_gpu = feats_b.to(device)

        # L2-normalize features for comparable scale with spatial coords
        feats_a_norm = torch.nn.functional.normalize(feats_a_gpu, p=2, dim=-1)
        feats_b_norm = torch.nn.functional.normalize(feats_b_gpu, p=2, dim=-1)

        target_coords_list = []
        target_feats_list = []

        pbar = ProgressBar(N)
        print(f"[TripoSF] Computing geomloss_feat correspondences (feature_weight={feature_weight:.2f})...")

        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            coords_batch = coords_a_gpu[start:end]  # (B, 3)
            feats_batch = feats_a_norm[start:end]   # (B, C)

            # Compute spatial distance: (B, M)
            spatial_dist_sq = torch.cdist(coords_batch, coords_b_gpu, p=2).pow(2)

            # Compute feature distance: (B, M)
            feature_dist_sq = torch.cdist(feats_batch, feats_b_norm, p=2).pow(2)

            # Combined distance with weighting
            combined_dist_sq = (
                (1.0 - feature_weight) * spatial_dist_sq +
                feature_weight * feature_dist_sq
            )

            # Softmax weights based on combined distance
            weights = torch.softmax(-combined_dist_sq / epsilon, dim=1)  # (B, M)

            # Weighted target coordinates and features (use original features)
            target_coords_batch = weights @ coords_b_gpu  # (B, 3)
            target_feats_batch = weights @ feats_b_gpu    # (B, C)

            target_coords_list.append(target_coords_batch.cpu())
            target_feats_list.append(target_feats_batch.cpu())

            pbar.update_absolute(end)

        target_coords = torch.cat(target_coords_list, dim=0)
        target_feats = torch.cat(target_feats_list, dim=0)

        return target_coords, target_feats

    def _interpolate_with_transport(
        self,
        coords_a: torch.Tensor,
        coords_b: torch.Tensor,
        feats_a: torch.Tensor,
        feats_b: torch.Tensor,
        T: torch.Tensor,
        t: float,
        resolution: int,
    ) -> tuple:
        """Generate interpolated voxels at time t using transport plan."""
        # Normalize transport rows (each source voxel's mass distribution)
        T_sum = T.sum(dim=1, keepdim=True)
        T_sum = T_sum.clamp(min=1e-10)  # Avoid division by zero
        T_normalized = T / T_sum

        # Compute target centroid for each source voxel
        target_coords = T_normalized @ coords_b  # (N, 3)
        target_feats = T_normalized @ feats_b  # (N, C)

        # Displacement interpolation (McCann)
        interp_coords = (1 - t) * coords_a + t * target_coords
        interp_feats = (1 - t) * feats_a + t * target_feats

        # Scale back to resolution
        interp_coords = interp_coords * resolution

        return interp_coords, interp_feats

    def _merge_duplicates(
        self,
        coords: torch.Tensor,
        feats: torch.Tensor,
        resolution: int,
    ) -> tuple:
        """Merge voxels at duplicate coordinates by averaging features."""
        # Create unique key for each coordinate
        key = (
            coords[:, 0] * resolution * resolution +
            coords[:, 1] * resolution +
            coords[:, 2]
        )

        unique_keys, inverse_idx = torch.unique(key, return_inverse=True)

        if len(unique_keys) == len(key):
            # No duplicates
            return coords, feats

        # Average features at duplicate locations
        num_unique = len(unique_keys)
        unique_feats = torch.zeros(
            num_unique, feats.shape[1],
            device=feats.device, dtype=feats.dtype
        )
        counts = torch.zeros(num_unique, device=feats.device, dtype=feats.dtype)

        unique_feats.scatter_add_(
            0,
            inverse_idx.unsqueeze(1).expand_as(feats),
            feats
        )
        counts.scatter_add_(
            0,
            inverse_idx,
            torch.ones_like(inverse_idx, dtype=feats.dtype)
        )

        unique_feats = unique_feats / counts.unsqueeze(1)

        # Reconstruct coordinates from keys
        unique_coords = torch.stack([
            unique_keys // (resolution * resolution),
            (unique_keys // resolution) % resolution,
            unique_keys % resolution
        ], dim=1)

        return unique_coords.long(), unique_feats


# Node mappings for ComfyUI registration
NODE_CLASS_MAPPINGS = {
    "TripoSFInterpolateLatent": TripoSFInterpolateLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TripoSFInterpolateLatent": "TripoSF Interpolate Latent",
}
