"""
ffgo_nodes — Custom ComfyUI nodes for the FFGo inference pipeline.

Nodes provided:
  FFGoBackgroundRemover  Remove backgrounds from reference images (rembg).
  FFGoFrameCompositor    Build the FFGo tiled first-frame composite.

Usage:
  Place this directory inside ComfyUI/custom_nodes/ and restart ComfyUI.
  Both nodes will appear under the "ffgo" category in the node browser.

Optional dependency (required only for FFGoBackgroundRemover):
  pip install rembg onnxruntime
"""

from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from .background_removal import FFGoBackgroundRemover
from .compositor import FFGoFrameCompositor


class FFGoExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            FFGoBackgroundRemover,
            FFGoFrameCompositor,
        ]


async def comfy_entrypoint() -> FFGoExtension:
    return FFGoExtension()
