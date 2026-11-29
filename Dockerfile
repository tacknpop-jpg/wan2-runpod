# wan2-runpod: Wan 2.2 I2V RunPod Serverless Endpoint
# Uses same Blackwell-optimized base as LTX deployment (includes CUDA dev tools,
# PyTorch, and RunPod-compatible infra). The runtime-only nvidia base was causing
# worker crashes because ComfyUI custom nodes need CUDA compilation at startup.
FROM wlsdml1114/engui_genai-base_blackwell:1.1

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Extra system deps (base already has most)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# RunPod SDK + websocket (base may have runpod but ensure latest)
RUN pip3 install --no-cache-dir --upgrade runpod websocket-client

# ComfyUI
WORKDIR /
RUN git clone https://github.com/comfyanonymous/ComfyUI.git && \
    cd /ComfyUI && \
    pip3 install --no-cache-dir -r requirements.txt

# Custom nodes
RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/city96/ComfyUI-GGUF && \
    cd ComfyUI-GGUF && pip3 install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-KJNodes && \
    cd ComfyUI-KJNodes && pip3 install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite && \
    cd ComfyUI-VideoHelperSuite && pip3 install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-WanVideoWrapper && \
    cd ComfyUI-WanVideoWrapper && pip3 install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/rgthree/rgthree-comfy && \
    cd rgthree-comfy && pip3 install --no-cache-dir -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/pythongosssss/ComfyUI-Custom-Scripts

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/wallen0322/ComfyUI-Wan22FMLF

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/Fannovel16/ComfyUI-Frame-Interpolation

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/yolain/ComfyUI-Easy-Use && \
    cd ComfyUI-Easy-Use && pip3 install --no-cache-dir -r requirements.txt
RUN cd /ComfyUI/custom_nodes && \ 
    git clone https://github.com/kijai/ComfyUI-MMAudio && \ 
    cd ComfyUI-MMAudio && pip3 install --no-cache-dir -r requirements.txt

# Download ALL models in parallel (~47GB baked into image to avoid NV dependency; +~7GB MMAudio below)
# Base diffusion models (2x ~7.5GB fp8), text encoders (~6.7GB fp8 + ~11.4GB bf16), VAE (~1GB),
# clip_vision (~1.2GB), upscaler (~64MB), 2x Lightning LoRAs (~1.3GB)
RUN mkdir -p /ComfyUI/models/diffusion_models /ComfyUI/models/text_encoders \
    /ComfyUI/models/upscale_models /ComfyUI/models/clip_vision \
    /ComfyUI/models/vae /ComfyUI/models/loras/HIGH /ComfyUI/models/loras/LOW && \
    curl -fL -o /ComfyUI/models/diffusion_models/Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors \
        https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/I2V/Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors & P1=$! ; \
    curl -fL -o /ComfyUI/models/diffusion_models/Wan2_2-I2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors \
        https://huggingface.co/Kijai/WanVideo_comfy_fp8_scaled/resolve/main/I2V/Wan2_2-I2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors & P2=$! ; \
    curl -fL -o /ComfyUI/models/clip_vision/clip_vision_h.safetensors \
        https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors & P3=$! ; \
    curl -fL -o /ComfyUI/models/vae/Wan2_1_VAE_bf16.safetensors \
        https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Wan2_1_VAE_bf16.safetensors & P4=$! ; \
    curl -fL -o /ComfyUI/models/upscale_models/RealESRGAN_x2plus.pth \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth & P5=$! ; \
    curl -fL -o /ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
        https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors & P6=$! ; \
    curl -fL -o /ComfyUI/models/loras/HIGH/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_v1030_rank_64_bf16.safetensors \
        https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_v1030_rank_64_bf16.safetensors & P7=$! ; \
    curl -fL -o /ComfyUI/models/loras/LOW/Wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors \
        https://huggingface.co/lightx2v/Wan2.2-Distill-Loras/resolve/main/wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors & P8=$! ; \
            curl -fL -o /ComfyUI/models/text_encoders/umt5-xxl-enc-bf16.safetensors \
            https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/umt5-xxl-enc-bf16.safetensors & P9=$! ; \
    wait $P1 && wait $P2 && wait $P3 && wait $P4 && wait $P5 && wait $P6 && wait $P7 && wait $P8 && wait $P9 && \
    echo "All model downloads complete"

# MMAudio (optional audio): fp16 44k weights + BigVGAN v2 44k vocoder.
# The pack auto-downloads the vocoder at runtime if absent; pre-seed it here
# with the same snapshot_download call the node uses, so jobs never download.
RUN mkdir -p /ComfyUI/models/mmaudio && \ 
    curl -fL -o /ComfyUI/models/mmaudio/mmaudio_large_44k_v2_fp16.safetensors \ 
    https://huggingface.co/Kijai/MMAudio_safetensors/resolve/main/mmaudio_large_44k_v2_fp16.safetensors && \ 
    curl -fL -o /ComfyUI/models/mmaudio/mmaudio_vae_44k_fp16.safetensors \ 
    https://huggingface.co/Kijai/MMAudio_safetensors/resolve/main/mmaudio_vae_44k_fp16.safetensors && \ 
    curl -fL -o /ComfyUI/models/mmaudio/mmaudio_synchformer_fp16.safetensors \ 
    https://huggingface.co/Kijai/MMAudio_safetensors/resolve/main/mmaudio_synchformer_fp16.safetensors && \ 
    curl -fL -o /ComfyUI/models/mmaudio/apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors \ 
    https://huggingface.co/Kijai/MMAudio_safetensors/resolve/main/apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors && \ 
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='nvidia/bigvgan_v2_44khz_128band_512x', local_dir='/ComfyUI/models/mmaudio/nvidia/bigvgan_v2_44khz_128band_512x', ignore_patterns=['*3m*'])"
# Verify critical model downloads (including base diffusion models)
RUN test -s /ComfyUI/models/diffusion_models/Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors && \
    test -s /ComfyUI/models/diffusion_models/Wan2_2-I2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors && \
    test -s /ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors && \
    test -s /ComfyUI/models/text_encoders/umt5-xxl-enc-bf16.safetensors && \
    test -s /ComfyUI/models/clip_vision/clip_vision_h.safetensors && \
    test -s /ComfyUI/models/vae/Wan2_1_VAE_bf16.safetensors && \ 
    test -s /ComfyUI/models/mmaudio/mmaudio_large_44k_v2_fp16.safetensors && \ 
    test -s /ComfyUI/models/mmaudio/mmaudio_vae_44k_fp16.safetensors && \ 
    test -s /ComfyUI/models/mmaudio/mmaudio_synchformer_fp16.safetensors && \ 
    test -s /ComfyUI/models/mmaudio/apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors && \ 
    test -s /ComfyUI/models/mmaudio/nvidia/bigvgan_v2_44khz_128band_512x/bigvgan_generator.pt && \
    echo "All baked model downloads verified"

# Copy our handler, workflow, and config
WORKDIR /app
COPY handler.py .
COPY handler_core.py .
COPY handler_svi.py .
COPY workflow/ workflow/
COPY extra_model_paths.yaml /ComfyUI/extra_model_paths.yaml
COPY entrypoint.sh .
RUN chmod +x /app/entrypoint.sh

CMD ["/app/entrypoint.sh"]
