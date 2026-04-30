import io
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from PIL import Image
from models import get_model, MODEL_REGISTRY
from core.security import verify_passkey

router = APIRouter()

@router.get("/")
async def status():
    return {"API server is live and working. Allowed routes -\nGET - /models, \nPOST - models/{model_name}/predict, \nPOST - face/models/{model_name}/predict]"}

@router.get("/models")
async def list_models():
    return {"models": list(MODEL_REGISTRY.keys())}

@router.post("/face/models/{model_name}/predict")
async def run_face_inference(
    model_name: str,
    file: UploadFile = File(...),
    passkey: str = Depends(verify_passkey)
):
    if model_name.lower() == "mouth":
        raise HTTPException(status_code=400, detail="Mouth model cannot be used as the second-stage model.")

    mouth_model = get_model("mouth")
    if not mouth_model:
        raise HTTPException(status_code=500, detail="Mouth detection model is not available.")

    ai_model = get_model(model_name)
    if not ai_model:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available models: {list(MODEL_REGISTRY.keys())}"
        )

    try:
        contents = await file.read()
        original_img = Image.open(io.BytesIO(contents)).convert("RGBA")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    try:
        mouth_result = mouth_model.predict(original_img)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Mouth detection error: {str(e)}")

    if not mouth_result or "crop" not in mouth_result:
        raise HTTPException(status_code=422, detail="No mouth detected in the image.")

    crop = mouth_result["crop"]
    box = mouth_result.get("box")
    if not box:
        raise HTTPException(status_code=500, detail="Mouth detection output is missing a bounding box.")

    x1, y1, x2, y2 = box
    orig_w, orig_h = original_img.size
    pad_x = int((x2 - x1) * 0.15)
    pad_y = int((y2 - y1) * 0.15)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(orig_w, x2 + pad_x)
    y2 = min(orig_h, y2 + pad_y)

    cropped_img = original_img.crop((x1, y1, x2, y2))

    try:
        result = ai_model.predict(cropped_img)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    if isinstance(result, Image.Image):
        if result.mode != "RGBA":
            result = result.convert("RGBA")

        alpha = result.split()[3]
        bbox = alpha.getbbox()
        if bbox is not None:
            result = result.crop(bbox)

        img_io = io.BytesIO()
        result.save(img_io, format="PNG", optimize=True)
        img_io.seek(0)
        return StreamingResponse(
            img_io,
            media_type="image/png",
            headers={"Content-Disposition": f"inline; filename='{model_name}_result.png'"}
        )
    elif isinstance(result, dict):
        return JSONResponse(content=result)
    else:
        raise HTTPException(status_code=500, detail="Unknown model output format.")

@router.post("/models/{model_name}/predict")
async def run_inference(
    model_name: str, 
    file: UploadFile = File(...), 
    passkey: str = Depends(verify_passkey)
):
    # 1. Fetch the requested model
    ai_model = get_model(model_name)
    if not ai_model:
        raise HTTPException(
            status_code=404, 
            detail=f"Model '{model_name}' not found. Available models: {list(MODEL_REGISTRY.keys())}"
        )

    # 2. Read and parse the uploaded image
    try:
        contents = await file.read()
        original_img = Image.open(io.BytesIO(contents)).convert("RGBA")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    # 3. Run Prediction
    try:
        result = ai_model.predict(original_img)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    # 4. Return correct response type based on what the model outputs
    if isinstance(result, Image.Image):
        img_io = io.BytesIO()
        result.save(img_io, format='PNG', optimize=True)
        img_io.seek(0)
        return StreamingResponse(
            img_io, 
            media_type="image/png",
            headers={"Content-Disposition": f"inline; filename='{model_name}_result.png'"}
        )
    elif isinstance(result, dict):
        return JSONResponse(content=result)
    else:
        raise HTTPException(status_code=500, detail="Unknown model output format.")