"""
FFGo Frame Pruner
-----------------
Drops the first frames from an IMAGE batch that comes out of VAEDecode.
"""

import torch
from comfy_api.latest import io


class FFGoFramePruner(io.ComfyNode):
    """
    Remove the first N frames from a decoded IMAGE batch before it reaches
    VHS_VideoCombine (or any other video-save node).

    Inputs:
        images        IMAGE batch [B, H, W, C] from VAEDecode.
        prune_count   Number of leading frames to drop (default 1).

    Output:
        images        Pruned IMAGE batch [B-prune_count, H, W, C].
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FFGoFramePruner",
            display_name="FFGo Frame Pruner",
            category="ffgo",
            description=(
                "Drops the first N frames from a VAEDecode IMAGE batch. "
                "Use this to remove the conditioning start frame that "
                "WanImageToVideo always places at index 0."
            ),
            inputs=[
                io.Image.Input(
                    "images",
                    tooltip="IMAGE batch from VAEDecode.",
                ),
                io.Int.Input(
                    "prune_count",
                    default=1,
                    min=1,
                    max=64,
                    step=1,
                    tooltip="Number of leading frames to remove (default 1).",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        prune_count: int = 1,
    ) -> io.NodeOutput:
        if prune_count >= images.shape[0]:
            raise ValueError(
                f"FFGoFramePruner: prune_count ({prune_count}) must be less than "
                f"the total number of frames ({images.shape[0]})."
            )
        return io.NodeOutput(images[prune_count:])