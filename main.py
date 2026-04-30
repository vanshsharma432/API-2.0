from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from core.config import Settings
from api.routes import router

app = FastAPI(
    title=Settings.PROJECT_NAME,
    version=Settings.VERSION,
    description="Unified API for medical imaging deep learning models.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def access():
    return {"message": "Welcome to the Unified Medical Image Segmentation API! Please refer to /docs for API documentation."}


app.include_router(router, prefix="/api")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
