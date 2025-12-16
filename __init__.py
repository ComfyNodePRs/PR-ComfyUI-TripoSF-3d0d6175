"""
ComfyUI-TripoSF: ComfyUI nodes for TripoSF high-resolution mesh reconstruction.

TripoSF reconstructs high-resolution 3D meshes (up to 1024³) from input meshes,
supporting arbitrary topology including open surfaces.

Nodes:
- (Down)Load TripoSF Model: Download and load the TripoSF VAE model
- TripoSF Preprocess: Prepare mesh (normalize, voxelize, sample points)
- TripoSF Process: Run inference to reconstruct high-resolution mesh

Integrates with GeometryPack's TRIMESH type for seamless mesh pipeline.
"""

import sys
from pathlib import Path

# Add package root to sys.path so triposf can be imported as top-level module
_package_root = Path(__file__).parent
if str(_package_root) not in sys.path:
    sys.path.insert(0, str(_package_root))

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
