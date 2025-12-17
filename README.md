# Z-Image-Turbo (GPU) - Docker

## Requisiti
- Driver NVIDIA
- NVIDIA Container Toolkit
- Docker + docker compose

## Build
docker compose build

## Avvio (API su :8000)
docker compose up

## Test API
curl -s http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt":"A photorealistic portrait, 35mm, shallow depth of field",
    "width":1024,
    "height":1024,
    "num_inference_steps":9,
    "guidance_scale":0.0,
    "seed":42
  }' | python3 -c 'import sys,json,base64; d=json.load(sys.stdin); open("api_out.png","wb").write(base64.b64decode(d["png_base64"]))'

## Predownload pesi (opzionale)
docker compose run --rm zimage bash /app/scripts/download_model.sh

## Note
- I pesi vengono cachati in ./data (HF_HOME=/data/hf).
- Se serve autenticazione Hugging Face: esporta HF_TOKEN nel compose o in ambiente.
