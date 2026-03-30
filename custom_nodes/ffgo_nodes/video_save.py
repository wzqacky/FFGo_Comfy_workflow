"""
FFGo Video Save
---------------
Encodes an IMAGE batch as an H.264 MP4 and writes it to the ComfyUI output
directory. Intended as a self-contained replacement for VHS_VideoCombine
"""

import os
from fractions import Fraction

import numpy as np
import torch

import folder_paths
from comfy_api.latest import io


class FFGoVideoSave(io.ComfyNode):
    """
    Encode a decoded IMAGE batch (e.g. from VAEDecode / FFGoFramePruner) as an
    H.264 MP4 and save it to the ComfyUI output directory.

    Inputs:
        images           IMAGE batch [B, H, W, 3] float32 0-1.
        frame_rate       Playback frame rate of the output video.
        filename_prefix  Output filename prefix.
        crf              H.264 Constant Rate Factor (0=lossless, 51=worst).
                         19 is visually lossless and matches the VHS default.
        pix_fmt          Pixel format. yuv420p is broadest device support;
                         yuv420p10le gives 10-bit colour depth.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FFGoVideoSave",
            display_name="FFGo Video Save",
            category="ffgo",
            description=(
                "Encode an IMAGE batch as an H.264 MP4 and write it to the "
                "ComfyUI output directory. Drop-in replacement for "
                "VHS_VideoCombine in the FFGo pipeline."
            ),
            inputs=[
                io.Image.Input(
                    "images",
                    tooltip="IMAGE batch [B, H, W, C] from VAEDecode or FFGoFramePruner.",
                ),
                io.Float.Input(
                    "frame_rate",
                    default=16.0,
                    min=1.0,
                    max=120.0,
                    step=1.0,
                    tooltip="Playback frame rate of the saved video.",
                ),
                io.String.Input(
                    "filename_prefix",
                    default="FFGo",
                    tooltip="Output filename prefix placed in the ComfyUI output directory.",
                ),
                io.Int.Input(
                    "crf",
                    default=19,
                    min=0,
                    max=51,
                    step=1,
                    tooltip=(
                        "H.264 Constant Rate Factor. "
                        "0=lossless, 51=worst quality, 19=visually lossless."
                    ),
                ),
                io.Combo.Input(
                    "pix_fmt",
                    options=["yuv420p", "yuv420p10le"],
                    default="yuv420p",
                    tooltip=(
                        "yuv420p: 8-bit, widest device support. "
                        "yuv420p10le: 10-bit, better colour depth."
                    ),
                ),
            ],
            outputs=[],
        )

    @staticmethod
    def _ensure_even(frames: np.ndarray) -> np.ndarray:
        """
        yuv420p/yuv420p10le require even width and height.
        Crop one pixel off the bottom/right edge if necessary.
        """
        B, H, W, C = frames.shape
        H_out = H - (H % 2)
        W_out = W - (W % 2)
        if H_out != H or W_out != W:
            frames = frames[:, :H_out, :W_out, :]
        return frames

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        frame_rate: float = 16.0,
        filename_prefix: str = "FFGo",
        crf: int = 19,
        pix_fmt: str = "yuv420p",
    ) -> io.NodeOutput:
        try:
            import av
        except ImportError as exc:
            raise ImportError(
                "PyAV is required for FFGoVideoSave.\n"
                "It ships with ComfyUI -- if missing: pip install av\n"
                f"(Original error: {exc})"
            ) from exc

        output_dir = folder_paths.get_output_directory()
        B, H, W, _ = images.shape

        # Resolve output path using ComfyUI standard counter logic.
        full_output_folder, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir, W, H
        )
        filepath = os.path.join(full_output_folder, f"{filename}_{counter:05d}_.mp4")

        # Convert float32 [0,1] tensor to uint8 numpy [B, H, W, 3].
        frames = (images.clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
        frames = cls._ensure_even(frames)
        _, H, W, _ = frames.shape

        # Encode with PyAV.
        container = av.open(filepath, mode="w")
        fps = Fraction(frame_rate).limit_denominator(1000)

        stream = container.add_stream("h264", rate=fps)
        stream.width = W
        stream.height = H
        stream.pix_fmt = pix_fmt
        stream.options = {"crf": str(crf), "preset": "slow"}

        for i in range(B):
            av_frame = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
            av_frame.pts = i
            for packet in stream.encode(av_frame):
                container.mux(packet)

        # Flush encoder.
        for packet in stream.encode():
            container.mux(packet)

        container.close()

        return io.NodeOutput()
