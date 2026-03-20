"""
FFGo Frame Compositor
---------------------
Constructs the structured first-frame composite required by the FFGo inference
strategy (arXiv 2511.15700).

FFGo insight: Wan-I2V treats the first frame as a "conceptual memory buffer".
By tiling multiple reference images (subjects + optional background) into the
first frame and conditioning on a learned <transition> text token, the model
draws visual identities from that composite when generating the video.

Layout produced by this node:
  ┌──────────┬──────────┬──────────┬──────────────────────────┐
  │          │          │          │                          │
  │ subject1 │ subject2 │ subject3 │        background        │
  │          │          │          │                          │
  └──────────┴──────────┴──────────┴──────────────────────────┘

- Subjects always occupy the LEFT portion of the canvas.
- The optional background tile is placed on the RIGHT (or LEFT via the
  `background_position` parameter).
- Every tile is centre-cropped and rescaled to fill its column exactly,
  so there are no letterbox bars.
- The canvas is always exactly `canvas_width × canvas_height` pixels.
"""

import torch
import comfy.utils

from comfy_api.latest import ComfyExtension, io
from typing import Optional


class FFGoFrameCompositor(io.ComfyNode):
    """
    Tile up to 4 subject reference images (and an optional background) into a
    single first-frame composite at the target Wan-I2V resolution.

    Inputs:
        canvas_width / canvas_height  Target video resolution (e.g. 1280 × 720).
        subject_1 … subject_4         Foreground subject reference images
                                      (subject_1 is required; the rest are optional).
        background                    Optional background scene reference.
        background_position           Place the background tile on the "left" or
                                      "right" side of the subject strip.
        subject_width_fraction        Fraction of canvas_width given to the subject
                                      strip when a background tile is present.
                                      Ignored when no background is connected.

    Output:
        composite_frame               Single IMAGE tensor [1, H, W, 3] ready to
                                      feed into WanImageToVideo's `start_image`.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FFGoFrameCompositor",
            display_name="FFGo Frame Compositor",
            category="ffgo",
            description=(
                "Constructs the FFGo tiled first-frame composite. "
                "Connect up to 4 background-removed subject images and an optional "
                "background scene, then wire the output to WanImageToVideo's "
                "start_image input. Append <transition> to your positive prompt."
            ),
            inputs=[
                io.Int.Input(
                    "canvas_width",
                    default=1280,
                    min=256,
                    max=4096,
                    step=16,
                    tooltip="Target video width — must match WanImageToVideo's width.",
                ),
                io.Int.Input(
                    "canvas_height",
                    default=720,
                    min=256,
                    max=4096,
                    step=16,
                    tooltip="Target video height — must match WanImageToVideo's height.",
                ),
                io.Image.Input(
                    "subject_1",
                    tooltip="Primary foreground subject reference (required).",
                ),
                io.Image.Input(
                    "subject_2",
                    optional=True,
                    tooltip="Second foreground subject reference (optional).",
                ),
                io.Image.Input(
                    "subject_3",
                    optional=True,
                    tooltip="Third foreground subject reference (optional).",
                ),
                io.Image.Input(
                    "subject_4",
                    optional=True,
                    tooltip="Fourth foreground subject reference (optional).",
                ),
                io.Image.Input(
                    "background",
                    optional=True,
                    tooltip=(
                        "Background scene reference (optional). "
                        "Gives the model a scene context to work within."
                    ),
                ),
                io.Combo.Input(
                    "background_position",
                    options=["right", "left"],
                    default="right",
                    tooltip="Side of the canvas where the background tile is placed.",
                ),
                io.Float.Input(
                    "subject_width_fraction",
                    default=0.5,
                    min=0.1,
                    max=0.9,
                    step=0.05,
                    tooltip=(
                        "Fraction of the canvas width reserved for the subject strip "
                        "when a background tile is present. E.g. 0.5 = subjects get "
                        "the left half, background gets the right half."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="composite_frame"),
            ],
        )

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    @classmethod
    def _resize_fill(
        cls,
        img: torch.Tensor,   # [B, H, W, C] float32
        target_w: int,
        target_h: int,
    ) -> torch.Tensor:
        """
        Centre-crop then rescale `img` to exactly (target_w × target_h).
        Uses comfy.utils.common_upscale which expects [B, C, H, W] format.
        """
        # [B, H, W, C] → [B, C, H, W]
        x = img.movedim(-1, 1).float()
        x = comfy.utils.common_upscale(x, target_w, target_h, "lanczos", "center")
        # [B, C, H, W] → [B, H, W, C]
        return x.movedim(1, -1)

    @classmethod
    def _distribute_widths(cls, total: int, n: int) -> list[int]:
        """
        Divide `total` pixels into `n` integer widths that sum to exactly `total`.
        Each share is as equal as possible; any remainder goes to the last tile.
        """
        base = total // n
        widths = [base] * n
        widths[-1] = total - base * (n - 1)
        return widths

    # ------------------------------------------------------------------ #
    # Main execution                                                        #
    # ------------------------------------------------------------------ #

    @classmethod
    def execute(
        cls,
        canvas_width: int,
        canvas_height: int,
        subject_1: torch.Tensor,
        subject_2: Optional[torch.Tensor] = None,
        subject_3: Optional[torch.Tensor] = None,
        subject_4: Optional[torch.Tensor] = None,
        background: Optional[torch.Tensor] = None,
        background_position: str = "right",
        subject_width_fraction: float = 0.5,
    ) -> io.NodeOutput:

        subjects = [s for s in [subject_1, subject_2, subject_3, subject_4]
                    if s is not None]
        has_bg = background is not None

        # ---------------------------------------------------------------- #
        # 1.  Compute pixel widths for each tile                            #
        # ---------------------------------------------------------------- #
        if has_bg:
            # Subject strip width and background tile width are complementary.
            subj_strip_w = max(16, round(canvas_width * subject_width_fraction))
            # Snap both to multiples of 8 (friendly for VAE encoding downstream).
            subj_strip_w = (subj_strip_w // 8) * 8
            bg_tile_w = canvas_width - subj_strip_w
            bg_tile_w = max(16, (bg_tile_w // 8) * 8)
            # Correct any rounding drift in total width.
            subj_strip_w = canvas_width - bg_tile_w

            subj_widths = cls._distribute_widths(subj_strip_w, len(subjects))
        else:
            bg_tile_w    = 0
            subj_widths  = cls._distribute_widths(canvas_width, len(subjects))

        # ---------------------------------------------------------------- #
        # 2.  Resize each tile                                              #
        # ---------------------------------------------------------------- #
        subject_tiles = [
            cls._resize_fill(s[:1], w, canvas_height)
            for s, w in zip(subjects, subj_widths)
        ]  # each: [1, H, tile_w, 3]

        # ---------------------------------------------------------------- #
        # 3.  Assemble the canvas                                           #
        # ---------------------------------------------------------------- #
        subject_strip = torch.cat(subject_tiles, dim=2)   # [1, H, subj_strip_w, 3]

        if has_bg:
            bg_tile = cls._resize_fill(background[:1], bg_tile_w, canvas_height)
            if background_position == "left":
                composite = torch.cat([bg_tile, subject_strip], dim=2)
            else:  # "right"
                composite = torch.cat([subject_strip, bg_tile], dim=2)
        else:
            composite = subject_strip

        # Safety clamp after any interpolation
        composite = composite.clamp(0.0, 1.0)

        # Final sanity check — should never be wrong, but better to know early.
        assert composite.shape[2] == canvas_width, (
            f"Compositor width mismatch: expected {canvas_width}, "
            f"got {composite.shape[2]}"
        )
        assert composite.shape[1] == canvas_height, (
            f"Compositor height mismatch: expected {canvas_height}, "
            f"got {composite.shape[1]}"
        )

        return io.NodeOutput(composite)  # [1, H, W, 3]
