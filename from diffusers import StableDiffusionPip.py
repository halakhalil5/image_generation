import os
import time
from io import BytesIO
from threading import Lock

# Keep linear algebra backends from spawning many worker threads on low-memory machines.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from diffusers import StableDiffusionPipeline
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
import uvicorn

MODEL_ID = os.getenv("IMAGE_MODEL_ID")
USE_TINY_FALLBACK = os.getenv("IMAGE_USE_TINY_FALLBACK", "0") == "1"

if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.float16
else:
    device = "cpu"
    dtype = torch.float32

if MODEL_ID:
    model_id = MODEL_ID
elif USE_TINY_FALLBACK:
    # Keep the lightweight model as an explicit opt-in fallback for constrained machines.
    model_id = "segmind/tiny-sd"
else:
    model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    use_safetensors=(device == "cuda"),
    low_cpu_mem_usage=True,
)
pipe = pipe.to(device)

# Avoid black-image replacement from safety filtering in local testing.
pipe.safety_checker = None
pipe.requires_safety_checker = False

if device == "cuda":
    pipe.enable_attention_slicing()
else:
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

# Diffusers schedulers keep mutable step state; protect the shared pipeline from concurrent use.
PIPE_LOCK = Lock()

QUALITY_SUFFIX = (
    "photorealistic, highly detailed, sharp focus, natural lighting, centered subject, macro photography"
)
NEGATIVE_PROMPT = (
    "abstract, blurry, low detail, distorted, deformed, duplicate subject, extra limbs, "
    "cartoon, illustration, painting, watermark, text"
)

app = FastAPI(title="Stable Diffusion API")


class GenerateRequest(BaseModel):
    prompt: str
    num_inference_steps: int = 20
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "device": device}


@app.post("/generate")
def generate_image(payload: GenerateRequest):
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    conditioned_prompt = f"{prompt}, {QUALITY_SUFFIX}"

    if payload.num_inference_steps < 1 or payload.num_inference_steps > 100:
        raise HTTPException(status_code=400, detail="num_inference_steps must be between 1 and 100")

    if payload.guidance_scale < 1.0 or payload.guidance_scale > 20.0:
        raise HTTPException(status_code=400, detail="guidance_scale must be between 1.0 and 20.0")

    if payload.width < 128 or payload.width > 512 or payload.width % 8 != 0:
        raise HTTPException(status_code=400, detail="width must be 128-512 and divisible by 8")

    if payload.height < 128 or payload.height > 512 or payload.height % 8 != 0:
        raise HTTPException(status_code=400, detail="height must be 128-512 and divisible by 8")

    request_start = time.perf_counter()
    total_steps = payload.num_inference_steps

    def progress_callback(step: int, timestep: int, latents):
        completed = step + 1
        elapsed = time.perf_counter() - request_start
        avg_step_time = elapsed / completed
        remaining_steps = max(total_steps - completed, 0)
        eta_seconds = avg_step_time * remaining_steps
        print(
            f"[generate] step {completed}/{total_steps} | elapsed={elapsed:.1f}s | eta={eta_seconds:.1f}s",
            flush=True,
        )

    try:
        with PIPE_LOCK:
            result = pipe(
                conditioned_prompt,
                num_inference_steps=payload.num_inference_steps,
                guidance_scale=payload.guidance_scale,
                width=payload.width,
                height=payload.height,
                negative_prompt=NEGATIVE_PROMPT,
                callback=progress_callback,
                callback_steps=1,
            )
    except (RuntimeError, MemoryError) as exc:
        raise HTTPException(status_code=500, detail=f"Image generation failed: {exc}") from exc

    total_time = time.perf_counter() - request_start
    print(f"[generate] completed in {total_time:.1f}s", flush=True)

    image = result.images[0]
    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    image_bytes.seek(0)

    return StreamingResponse(
        image_bytes,
        media_type="image/png",
        headers={"Content-Disposition": "inline; filename=generated.png"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)