from core.config import settings
from .unet import UNet
from .yolo import YOLOSegmentationModel, YOLODetectionModel

# Register all available models here
MODEL_REGISTRY = {
    "unet": UNet(model_path=settings.UNET_PATH),
    "unet-enhanced": UNet(model_path=settings.UNET_ENHANCED_PATH),
    "deeplabv3": UNet(model_path=settings.DEEPLABV3_PATH),
    "yolov8s": YOLOSegmentationModel(model_path=settings.YOLOV8S_PATH),
    "yolov8l": YOLOSegmentationModel(model_path=settings.YOLOV8L_PATH),
    "yolo11s": YOLOSegmentationModel(model_path=settings.YOLO11S_PATH),
    "yolo11l": YOLOSegmentationModel(model_path=settings.YOLO11L_PATH),
    "mouth": YOLODetectionModel(model_path=settings.MOUTH_PATH)
}

def get_model(model_name: str):
    model_instance = MODEL_REGISTRY.get(model_name.lower())
    
    if not model_instance:
        return None

    model_instance.load_model()
    return model_instance