import cv2
from huggingface_hub import hf_hub_download
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO  # Keep this import
from models.base import BaseModel
from core.config import settings

class YOLOSegmentationModel(BaseModel):
    def load_model(self):
        if self.model is None:
            print(f"Loading YOLO model from {self.model_path} into RAM...")
            if not settings.HF_MODEL_TOKEN:
                raise ValueError("HF_MODEL_TOKEN is not set in the environment variables.")
            cached_model_path = hf_hub_download(
                repo_id="vansh-vs-sharma/dental-image-segmentation", # Your New Model Repo
                filename=self.model_path, # The exact name of the file you uploaded
                token=settings.HF_MODEL_TOKEN
            )
            self.model = YOLO(cached_model_path)

    def predict(self, original_img: Image.Image) -> Image.Image:
        # Resize input
        img_resized = original_img.resize((512, 512))
        # Ensure it is RGB so cv2.cvtColor works correctly later
        img_array = np.array(img_resized.convert("RGB"))

        # Inference
        results = self.model.predict(source=img_array, conf=0.25, save=False, retina_masks=True)
        result = results[0]

        # If no teeth are detected, return the original image untouched
        if result.masks is None:
            return Image.fromarray(img_array)

        # Merge masks into one binary map
        all_masks = result.masks.data
        merged_mask = torch.any(all_masks, dim=0).float().cpu().numpy()

        # REMOVED redundant cv2.resize here since merged_mask is already 512x512
        semantic_mask = (merged_mask > 0.5).astype(np.uint8)

        # Smoothing
        kernel = np.ones((3, 3), np.uint8)
        semantic_mask = cv2.morphologyEx(semantic_mask, cv2.MORPH_OPEN, kernel)

        # Create the Cutout
        rgba_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2RGBA)
        rgba_img[:, :, 3] = (semantic_mask * 255)

        # Dynamic Bounding Box Crop
        coords = np.argwhere(semantic_mask > 0)
        if coords.size > 0:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            
            # 15px padding
            cutout = rgba_img[
                max(0, y_min-15):min(512, y_max+15), 
                max(0, x_min-15):min(512, x_max+15)
            ]
        else:
            cutout = rgba_img

        return Image.fromarray(cutout)

class YOLODetectionModel(BaseModel):
    def load_model(self):
        if self.model is None:
            print(f"Loading YOLO detection model from {self.model_path} into RAM...")
            if not settings.HF_MODEL_TOKEN:
                raise ValueError("HF_MODEL_TOKEN is not set in the environment variables.")
            cached_model_path = hf_hub_download(
                repo_id="vansh-vs-sharma/dental-image-segmentation", # Your New Model Repo
                filename=self.model_path, # The exact name of the file you uploaded
                token=settings.HF_MODEL_TOKEN
            )
            self.model = YOLO(cached_model_path)

    def predict(self, original_img: Image.Image):
        img_array = np.array(original_img.convert("RGB"))

        results = self.model.predict(source=img_array, conf=0.25, save=False)
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return None

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confs))
        x1, y1, x2, y2 = boxes[best_idx]

        img_w, img_h = original_img.size
        x1 = max(0, min(int(x1), img_w))
        y1 = max(0, min(int(y1), img_h))
        x2 = max(0, min(int(x2), img_w))
        y2 = max(0, min(int(y2), img_h))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = original_img.crop((x1, y1, x2, y2))
        return {"crop": crop, "box": [x1, y1, x2, y2]}