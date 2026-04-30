import os

class Settings:
    # API Settings
    PROJECT_NAME: str = "Unified Medical AI API"
    VERSION: str = "1.0.0"

    # Security
    # Fallback to '***' if 'hello' environment variable is missing
    API_SECRET_KEY: str = os.getenv("API_PASSKEY")  # Fallback to API_PASSKEY if 'hello' is not set
    HF_MODEL_TOKEN: str = os.environ.get("HF_MODEL_TOKEN")
    # Model Parameters
    IMG_WIDTH: int = 512
    IMG_HEIGHT: int = 512
    BACKBONE: str = "resnet34"

    # Model Paths
    UNET_PATH: str = "U-Net.keras"
    UNET_ENHANCED_PATH: str = "U-Net_Enhanced.keras"
    DEEPLABV3_PATH: str = "DeepLabV3.keras"
    YOLOV8S_PATH: str = "YOLOv8s.pt"
    YOLOV8L_PATH: str = "YOLOv8l.pt"
    YOLO11S_PATH: str = "YOLO11s.pt"
    YOLO11L_PATH: str = "YOLO11l.pt"
    MOUTH_PATH: str = "Mouth_Detection.pt"

# Instantiate settings to be imported across the app
settings = Settings()
