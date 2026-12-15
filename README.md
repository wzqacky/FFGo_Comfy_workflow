# FFGo for ComfyUI

Generate a video from a scene reference, up to four object references, and a text prompt. FFGo packs the references into a single conditioning frame and uses the FFGo LoRAs with Wan 2.2 I2V. The compositor places the main entity on the right and the object references on the left.

This workflow uses the method and adapters from **First Frame Is the Place to Go for Video Content Customization** by **Jingxi Chen, Zongxia Li, Zhichao Liu, Guangyao Shi, Xiyang Wu, Fuxiao Liu, Cornelia Ferm&uuml;ller, Brandon Y. Feng, and Yiannis Aloimonos** (CVPR 2026). [Paper](https://arxiv.org/abs/2511.15700) | [Project page](https://firstframego.github.io/) | [Authors' code](https://github.com/zli12321/FFGO-Video-Customization) | [HF Adapters download](https://huggingface.co/Video-Customization/FFGO-Lora-Adapter)

## Quick start

### 1. Install the workflow and nodes
Download and setup ComfyUI from https://github.com/Comfy-Org/ComfyUI first.

Use a working ComfyUI installation with Wan 2.2 support. Activate the same Python environment you use to launch ComfyUI, then run the following in Bash.

```bash
COMFYUI=path/to/ComfyUI

cd FFGo_comfy_workflows
mkdir -p COMFYUI/custom_nodes/FFGo_nodes/
cp -R custom_nodes/ffgo_nodes/. "$COMFYUI/custom_nodes/FFGo_nodes/"
cp "workflows/FFGo.json" "$COMFYUI/user/default/workflows/FFGo.json"
pip install -r "requirements.txt"
```

Install these two community node packs through ComfyUI Manager or their linked installation instructions.

- **ComfyUI_LayerStyle** provides `LayerUtility: CropByMask V2` to crop object references using their foreground masks. [ComfyUI_LayerStyle](https://github.com/chflame163/ComfyUI_LayerStyle)
- **ComfyUI-VideoHelperSuite** provides `VHS_VideoCombine` to write H.264 MP4s. Make FFmpeg available to ComfyUI, for example by installing it on your system and checking `ffmpeg -version`. [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)

The included [requirements.txt](requirements.txt) installs rembg with CPU ONNX Runtime for object cutouts.

### 2. Download the checkpoints

Run the following with the same `COMFYUI` variable. Allow about 43 GB of disk space for the six files. The commands save them under the names selected by the workflow. [Wan 2.2 checkpoints](https://huggingface.co/Comfy-Org/Wan-2.2/tree/main/split_files) | [Kijai's ComfyUI-format FFGo LoRAs](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/LoRAs/Wan22_FFGO)

```bash
mkdir -p "$COMFYUI/models/"{diffusion_models,loras,text_encoders,vae}

WAN_URL="https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files"
FFGO_LORA_URL="https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_FFGO"

wget -c -O "$COMFYUI/models/diffusion_models/wan2.2_i2v_high_noise_model.safetensors" \
  "$WAN_URL/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
wget -c -O "$COMFYUI/models/diffusion_models/wan2.2_i2v_low_noise_model.safetensors" \
  "$WAN_URL/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
wget -c -O "$COMFYUI/models/loras/high_noise_model.safetensors" \
  "$FFGO_LORA_URL/Wan22_FFGO-LoRA-HIGH_bf16.safetensors"
wget -c -O "$COMFYUI/models/loras/low_noise_model.safetensors" \
  "$FFGO_LORA_URL/Wan22_FFGO-LoRA-LOW_bf16.safetensors"
wget -c -O "$COMFYUI/models/text_encoders/umt5_xxl_fp16.safetensors" \
  "$WAN_URL/text_encoders/umt5_xxl_fp16.safetensors"
wget -c -O "$COMFYUI/models/vae/wan_2.1_vae.safetensors" \
  "$WAN_URL/vae/wan_2.1_vae.safetensors"
```

## Demonstrations

Each case (crawled from FFGo official repository) includes the reference images, the conditioning composite, and a generated MP4.

| Example | Conditioning composite | Generated video |
| --- | --- | --- |
| [Goku](assets/test_cases/12_goku/) | <img src="assets/test_cases/12_goku/composite.png" alt="Goku conditioning composite" width="320"> | [Watch MP4](assets/test_cases/12_goku/result.mp4) |
| [Undersea swim](assets/test_cases/39_undersea_swim/) | <img src="assets/test_cases/39_undersea_swim/composite.png" alt="Undersea swim conditioning composite" width="320"> | [Watch MP4](assets/test_cases/39_undersea_swim/result.mp4) |
| [Four toys](assets/test_cases/50_4_toys/) | <img src="assets/test_cases/50_4_toys/composite.png" alt="Four toys conditioning composite" width="320"> | [Watch MP4](assets/test_cases/50_4_toys/result.mp4) |
| [Potter with three objects](assets/test_cases/potter_3obj/) | <img src="assets/test_cases/potter_3obj/composite.png" alt="Potter conditioning composite" width="320"> | [Watch MP4](assets/test_cases/potter_3obj/result.mp4) |

## Cite the original paper

```bibtex
@inproceedings{chen2026firstframe,
  title     = {First Frame Is the Place to Go for Video Content Customization},
  author    = {Chen, Jingxi and Li, Zongxia and Liu, Zhichao and Shi, Guangyao
               and Wu, Xiyang and Liu, Fuxiao and Ferm{\"u}ller, Cornelia
               and Feng, Brandon Y. and Aloimonos, Yiannis},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {9243--9252},
  year      = {2026}
}
```