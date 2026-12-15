"""Arrange FFGo references on a white canvas for Wan image-to-video.
- Objects on the left half of the canva, max. supporting 4 (2x2)
- Main entity (background) on the right half of the canva.
"""

import torch

import comfy.utils
from comfy_api.latest import io


class FFGoFrameCompositor(io.ComfyNode):
    """Stack object references on the left and place the main entity on the right."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FFGoFrameCompositor",
            display_name="FFGo Frame Compositor",
            category="ffgo",
            description=(
                "Fits up to four object references in a vertical stack, with the optional "
                "main entity on the right. Connect the composite to WanImageToVideo's start_image."
            ),
            inputs=[
                io.Int.Input("canvas_width", default=1280, min=256, max=4096, step=16),
                io.Int.Input("canvas_height", default=720, min=256, max=4096, step=16),
                io.Image.Input("object_1"),
                io.Image.Input("object_2", optional=True),
                io.Image.Input("object_3", optional=True),
                io.Image.Input("object_4", optional=True),
                io.Image.Input("main_entity", optional=True),
                io.Float.Input(
                    "object_width_fraction", default=0.5, min=0.1, max=0.9, step=0.05,
                    tooltip="Fraction of the canvas reserved for the object stack when a main entity is connected.",
                ),
            ],
            outputs=[io.Image.Output(display_name="composite_frame")],
        )

    @staticmethod
    def _place(
        canvas: torch.Tensor,
        image: torch.Tensor,
        left: int,
        top: int,
        width: int,
        height: int,
        padding: int = 2,
    ) -> None:
        image = image[:1].float()
        if image.shape[-1] == 4:
            alpha = image[..., 3:4]
            image = image[..., :3] * alpha + (1.0 - alpha)

        image_height, image_width = image.shape[1:3]
        scale = min(width / image_width, (height - 2 * padding) / image_height)
        fitted_width = max(1, round(image_width * scale))
        fitted_height = max(1, round(image_height * scale))
        fitted = comfy.utils.common_upscale(
            image.movedim(-1, 1), fitted_width, fitted_height, "lanczos", "disabled",
        ).movedim(1, -1)
        x = left + (width - fitted_width) // 2 # x = left
        y = top + (height - fitted_height) // 2 # y = top + padding
        canvas[:, y:y + fitted_height, x:x + fitted_width] = fitted.to(canvas)

    @classmethod
    def execute(
        cls,
        canvas_width: int,
        canvas_height: int,
        object_1: torch.Tensor,
        object_2: torch.Tensor | None = None,
        object_3: torch.Tensor | None = None,
        object_4: torch.Tensor | None = None,
        main_entity: torch.Tensor | None = None,
        object_width_fraction: float = 0.5,
    ) -> io.NodeOutput:
        objects = [image for image in (object_1, object_2, object_3, object_4) if image is not None]
        object_width = canvas_width
        if main_entity is not None:
            object_width = round(canvas_width * object_width_fraction)

        canvas = object_1.new_ones((1, canvas_height, canvas_width, 3), dtype=torch.float32)

        col = max(1, len(objects) // 2)
        row = len(objects) // col
        
        for i in range(row):
            for j in range(col):
                top = i * canvas_height // row
                bottom = (i + 1) * canvas_height // row
                left = j * object_width // col
                right = (j + 1) * object_width // col
                image = objects[i * col + j]
                cls._place(canvas, image, left, top, right - left, bottom - top, padding=2)

        if main_entity is not None:
            cls._place(canvas, main_entity, object_width, 0, canvas_width - object_width,
                       canvas_height, padding=2)

        return io.NodeOutput(canvas)
