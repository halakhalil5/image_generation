from io import BytesIO

from diffusers import StableDiffusionPipeline
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
import uvicorn

model_id = "runwayml/stable-diffusion-v1-5"

if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.float16
else:
    device = "cpu"
    dtype = torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
)
pipe = pipe.to(device)

# Avoid black-image replacement from safety filtering in local testing.
pipe.safety_checker = None
pipe.requires_safety_checker = False

if device == "cuda":
    pipe.enable_attention_slicing()

app = FastAPI(title="Stable Diffusion API")


class GenerateRequest(BaseModel):
    prompt: str
    num_inference_steps: int = 20
    guidance_scale: float = 7.5


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "device": device}


@app.post("/generate")
def generate_image(payload: GenerateRequest):
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    if payload.num_inference_steps < 1 or payload.num_inference_steps > 100:
        raise HTTPException(status_code=400, detail="num_inference_steps must be between 1 and 100")

    if payload.guidance_scale < 1.0 or payload.guidance_scale > 20.0:
        raise HTTPException(status_code=400, detail="guidance_scale must be between 1.0 and 20.0")

    result = pipe(
        prompt,
        num_inference_steps=payload.num_inference_steps,
        guidance_scale=payload.guidance_scale,
    )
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