"""
FFGo Background Remover
-----------------------
Removes the background from a reference image using rembg (U²-Net / IS-Net).
Produces a clean foreground image and an alpha mask, both ready to feed into
the FFGo Frame Compositor.

Dependency:
    pip install rembg onnxruntime          # CPU inference
    pip install rembg onnxruntime-gpu      # GPU inference (optional)
"""

import torch
import numpy as np

from comfy_api.latest import ComfyExtension, io
from typing_extensions import override


# rembg model choices exposed to the user, ordered from fastest to highest quality.
_REMBG_MODELS = [
    "isnet-general-use",   # IS-Net: best general quality
    "u2net",               # U²-Net: reliable all-purpose
    "u2netp",              # U²-Net lite: faster, slightly lower quality
    "u2net_human_seg",     # U²-Net tuned for people
    "silueta",             # Silhouette: sharp edges, good for products
]


class FFGoBackgroundRemover(io.ComfyNode):
    """
    Remove the background from one or more images using rembg.

    Outputs:
    - image:      RGB image composited over the chosen background colour.
    - alpha_mask: Greyscale foreground mask (1 = foreground, 0 = background).
                  Suitable as a MASK input to any compositing node.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FFGoBackgroundRemover",
            display_name="FFGo Background Remover",
            category="ffgo/preprocessing",
            description=(
                "Removes the background from a reference image using rembg. "
                "Outputs a clean foreground image and an alpha mask. "
                "Requires: pip install rembg onnxruntime"
            ),
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input(
                    "model",
                    options=_REMBG_MODELS,
                    default="isnet-general-use",
                    tooltip=(
                        "Background removal model. "
                        "'isnet-general-use' gives the best general results. "
                        "'u2net_human_seg' is optimised for people."
                    ),
                ),
                io.Combo.Input(
                    "background",
                    options=["white", "black", "green_screen"],
                    default="white",
                    tooltip=(
                        "Colour to fill the removed background with in the output image. "
                        "Choose 'green_screen' if you want to key it out later."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Mask.Output(display_name="alpha_mask"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,   # [B, H, W, 3] float32 0-1
        model: str,
        background: str,
    ) -> io.NodeOutput:
        # ------------------------------------------------------------------ #
        # Lazy import: rembg is an optional dependency.  Give a clear message #
        # if the user hasn't installed it yet.                                 #
        # ------------------------------------------------------------------ #
        try:
            from rembg import remove, new_session
            from PIL import Image as PILImage
        except ImportError as exc:
            raise ImportError(
                "rembg is required for FFGoBackgroundRemover.\n"
                "Install it with:  pip install rembg onnxruntime\n"
                f"(Original error: {exc})"
            ) from exc

        # Build the rembg session once per call (model weights are cached on
        # disk by rembg after the first download).
        session = new_session(model)

        # Background fill values for the three colour options.
        _BG_RGB = {
            "white":        np.array([1.0, 1.0, 1.0], dtype=np.float32),
            "black":        np.array([0.0, 0.0, 0.0], dtype=np.float32),
            "green_screen": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        }
        bg_rgb = _BG_RGB[background]

        results_img  = []
        results_mask = []

        for i in range(image.shape[0]):
            # ---- Convert ComfyUI tensor slice to a PIL Image ------------- #
            np_img = (image[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            pil_in = PILImage.fromarray(np_img, mode="RGB")

            # ---- Run rembg (returns RGBA PIL Image) ---------------------- #
            pil_out = remove(pil_in, session=session)
            rgba = np.array(pil_out).astype(np.float32) / 255.0  # [H, W, 4]

            alpha = rgba[:, :, 3]    # [H, W]  foreground mask
            rgb   = rgba[:, :, :3]   # [H, W, 3]

            # ---- Alpha-composite foreground over chosen background ------- #
            composited = rgb * alpha[:, :, None] + bg_rgb * (1.0 - alpha[:, :, None])
            composited = composited.clip(0.0, 1.0)

            results_img.append(torch.from_numpy(composited))
            results_mask.append(torch.from_numpy(alpha))

        return io.NodeOutput(
            torch.stack(results_img),   # [B, H, W, 3]
            torch.stack(results_mask),  # [B, H, W]
        )
