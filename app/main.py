from __future__ import annotations

import logging
import sys
from io import BytesIO
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image

from diffusers import ZImagePipeline, ZImageImg2ImgPipeline  # img2img pipeline


# =========================
# Logging
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("zimage-service")


MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"

app = FastAPI(title="Z-Image-Turbo Microservice", version="1.1.0")

txt2img: Optional[ZImagePipeline] = None
img2img: Optional[ZImageImg2ImgPipeline] = None


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    width: int = 1024
    height: int = 1024
    steps: int = 9
    guidance_scale: float = 0.0
    seed: int = 42
    filename: str = "zimage.png"


@app.on_event("startup")
def startup() -> None:
    global txt2img, img2img

    logger.info("Starting Z-Image-Turbo service")
    if not torch.cuda.is_available():
        logger.error("CUDA not available. Container started without GPU.")
        raise RuntimeError("CUDA non disponibile. Avvia il container con GPU.")

    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"CUDA capability: {torch.cuda.get_device_capability(0)}")

    dtype = torch.bfloat16

    # --- txt2img ---
    logger.info("Loading txt2img pipeline (first run may download weights)...")
    txt2img = ZImagePipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
    )
    logger.info("txt2img weights loaded. Moving to CUDA...")
    txt2img = txt2img.to("cuda")
    logger.info("txt2img pipeline ready on GPU")

    # --- img2img ---
    logger.info("Loading img2img pipeline (first run may download weights)...")
    img2img = ZImageImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        low_cpu_mem_usage=False,
    )
    logger.info("img2img weights loaded. Moving to CUDA...")
    img2img = img2img.to("cuda")
    logger.info("img2img pipeline ready on GPU")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


@app.post("/generate", summary="txt2img: genera PNG e forza download")
def generate(req: GenerateRequest):
    if txt2img is None:
        raise HTTPException(status_code=503, detail="txt2img pipeline not loaded")

    logger.info(f"txt2img requested | prompt='{req.prompt[:120]}'")
    g = torch.Generator("cuda").manual_seed(req.seed)

    image = txt2img(
        req.prompt,
        width=req.width,
        height=req.height,
        num_inference_steps=req.steps,
        guidance_scale=req.guidance_scale,
        generator=g,
    ).images[0]

    logger.info("txt2img completed")

    buf = BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    filename = (req.filename.strip() or "zimage.png")
    if not filename.lower().endswith(".png"):
        filename += ".png"

    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/img2img", summary="img2img: carica un'immagine e forza download")
async def image_to_image(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    strength: float = Form(0.6),
    steps: int = Form(9),
    guidance_scale: float = Form(0.0),
    seed: int = Form(42),
    filename: str = Form("zimage_img2img.png"),
):
    """
    img2img:
      - prompt: istruzione testuale
      - image: immagine di input (png/jpg/webp)
      - strength: quanto “allontanarsi” dall’input (0..1 tipicamente)
    """
    if img2img is None:
        raise HTTPException(status_code=503, detail="img2img pipeline not loaded")

    if not (0.0 <= strength <= 1.0):
        raise HTTPException(status_code=400, detail="strength deve essere tra 0.0 e 1.0")

    logger.info(f"img2img requested | prompt='{prompt[:120]}' | strength={strength} | steps={steps}")

    # Leggi upload
    raw = await image.read()
    try:
        init_image = Image.open(BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Immagine non valida o formato non supportato")

    g = torch.Generator("cuda").manual_seed(seed)

    out = img2img(
        prompt=prompt,
        image=init_image,
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=g,
    ).images[0]

    logger.info("img2img completed")

    buf = BytesIO()
    out.save(buf, format="PNG")
    buf.seek(0)

    out_name = (filename.strip() or "zimage_img2img.png")
    if not out_name.lower().endswith(".png"):
        out_name += ".png"

    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )
