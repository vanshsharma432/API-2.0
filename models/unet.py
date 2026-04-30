import os
import warnings
from huggingface_hub import hf_hub_download
import numpy as np
import tensorflow as tf
from PIL import Image
from core.config import settings
from .base import BaseModel

# Suppress warnings
os.environ['SM_FRAMEWORK'] = 'tf.keras'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
warnings.filterwarnings("ignore", category=UserWarning, module="keras")

import segmentation_models as sm

class UNet(BaseModel):
    def __init__(self, model_path: str):
        super().__init__(model_path)
        self.preprocess_input = None

    def load_model(self):
        # Lazy Loading: Only load if it hasn't been loaded yet
        if self.model is None:
            print(f"Loading Dental U-Net from {self.model_path} into RAM...")
            if not settings.HF_MODEL_TOKEN:
                raise ValueError("HF_MODEL_TOKEN is not set in the environment variables.")
            cached_model_path = hf_hub_download(
                repo_id="vansh-vs-sharma/dental-image-segmentation", # Your New Model Repo
                filename=self.model_path, # The exact name of the file you uploaded
                token=settings.HF_MODEL_TOKEN
            )
            
            self.model = tf.keras.models.load_model(cached_model_path, compile=False)
            self.preprocess_input = sm.get_preprocessing(settings.BACKBONE)

    def predict(self, original_img: Image.Image) -> Image.Image:
        orig_width, orig_height = original_img.size

        # Preprocess
        input_img = original_img.convert("RGB").resize((settings.IMG_WIDTH, settings.IMG_HEIGHT))
        img_array = np.array(input_img)
        X = np.expand_dims(img_array, axis=0)
        X = self.preprocess_input(X)

        # Predict
        prediction = self.model.predict(X)
        mask_array = (prediction[0] > 0.5).astype(np.uint8) * 255
        
        # Postprocess: Resize Mask & Cutout
        mask_img = Image.fromarray(mask_array.squeeze(), mode='L')
        mask_img = mask_img.resize((orig_width, orig_height), resample=Image.BILINEAR)

        separated_img = Image.new("RGBA", (orig_width, orig_height), (0, 0, 0, 0))
        separated_img.paste(original_img, (0, 0), mask=mask_img)

        return separated_img