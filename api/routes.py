import io
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from PIL import Image
from models import get_model, MODEL_REGISTRY
from core.security import verify_passkey

router = APIRouter()

@router.get("/models")
async def list_models():
    return {"models": list(MODEL_REGISTRY.keys())}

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
        # If it's an image (like Dental U-Net)
        img_io = io.BytesIO()
        result.save(img_io, format='PNG', optimize=True)
        img_io.seek(0)
        return StreamingResponse(
            img_io, 
            media_type="image/png",
            headers={"Content-Disposition": f"inline; filename='{model_name}_result.png'"}
        )
    elif isinstance(result, dict):
        # If it's JSON data (like the Bone Fracture example)
        return JSONResponse(content=result)
    else:
        raise HTTPException(status_code=500, detail="Unknown model output format.")