from abc import ABC, abstractmethod

class BaseModel(ABC):
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None # Starts as None for Lazy Loading

    @abstractmethod
    def load_model(self):
        """Loads the model weights into RAM."""
        pass

    @abstractmethod
    def predict(self, original_img):
        """
        Takes a PIL image, processes it, runs inference, 
        and returns the final result (an Image, JSON, etc.).
        """
        pass