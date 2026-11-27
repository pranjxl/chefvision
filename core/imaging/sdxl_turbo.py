"""SDXL-Turbo on the local GPU through Hugging Face diffusers.

SDXL-Turbo is a distilled model made to produce a picture in 1-4 steps without classifier-free guidance,
so one 512x512 dish takes a few seconds on an RTX 3060. Check the model's licence on its Hugging Face page
before using it commercially.
"""
import threading

from django.conf import settings

from .base import ImageBackend, ImageUnavailable


GB = 1024 ** 3
FULL_GPU_BYTES = 10 * GB   # SDXL in fp16 needs about 7 GB for weights plus working memory


def choose_offload(mode: str, total_vram_bytes: int) -> str:
    """Pick how to fit the model on the GPU: "none" (all on the GPU), "model" or "sequential" (swap parts to RAM).

    "auto" keeps everything on the GPU only when there is plenty of memory. A 6 GB laptop card cannot hold SDXL, and
    letting the driver spill into system RAM instead is several times slower than swapping parts deliberately.
    """
    mode = (mode or "auto").lower()
    if mode == "auto":
        return "none" if total_vram_bytes >= FULL_GPU_BYTES else "model"
    if mode not in ("none", "model", "sequential"):
        raise ImageUnavailable(f"Unknown IMAGE_OFFLOAD {mode!r}. Use auto, none, model or sequential.")
    return mode


class SDXLTurboBackend(ImageBackend):
    name = "sdxl-turbo"

    def __init__(self):
        self._pipe = None
        self._lock = threading.Lock()

    def _load(self):
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise ImageUnavailable(
                "The image packages are not installed. Run: pip install -r requirements-ml.txt") from exc
        if not torch.cuda.is_available():
            raise ImageUnavailable("No CUDA GPU was found, and SDXL-Turbo is too slow on a CPU. Check your torch install.")
        pipe = AutoPipelineForText2Image.from_pretrained(settings.IMAGE_MODEL, torch_dtype=torch.float16, variant="fp16")
        mode = choose_offload(settings.IMAGE_OFFLOAD, torch.cuda.get_device_properties(0).total_memory)
        if mode == "model":
            pipe.enable_model_cpu_offload()        # each part (text encoders, UNet, VAE) visits the GPU only while it runs
        elif mode == "sequential":
            pipe.enable_sequential_cpu_offload()   # smallest memory use, slowest
        else:
            pipe.to("cuda")
        pipe.vae.enable_slicing()   # on the VAE itself: the pipeline-level helper was removed in diffusers 0.43
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def generate(self, prompt: str, seed: int):
        with self._lock:
            if self._pipe is None:
                self._pipe = self._load()   # raises ImageUnavailable if torch/diffusers/CUDA are missing
            import torch
            generator = torch.Generator("cuda").manual_seed(int(seed))
            try:
                result = self._pipe(
                    prompt=prompt, num_inference_steps=settings.IMAGE_STEPS, guidance_scale=0.0,
                    width=settings.IMAGE_SIZE, height=settings.IMAGE_SIZE, generator=generator,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    raise ImageUnavailable("The GPU ran out of memory. Close other GPU apps and try again.") from exc
                raise
            torch.cuda.empty_cache()
            return result.images[0]
