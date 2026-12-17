import os
import numpy as np
from PIL import Image

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

class WasteClassifier:
    def __init__(self, model_path):
        self.model = None
        if os.path.exists(model_path):
            try:
                from tensorflow.keras.models import load_model
                self.model = load_model(model_path)
            except Exception as exc:
                print("Could not load model:", exc)

    def predict(self, image_path):
        if self.model is None:
            raise RuntimeError("Trained model not found. Download and arrange the dataset, then run: python train.py. See README.md.")
        image = Image.open(image_path).convert("RGB").resize((224, 224))
        data = np.expand_dims(np.asarray(image, dtype=np.float32) / 255.0, axis=0)
        probs = self.model.predict(data, verbose=0)[0]
        best = int(np.argmax(probs))
        tips = {
            "cardboard": "Keep cardboard clean and dry, flatten it, and recycle it where accepted.",
            "glass": "Separate glass as required by local rules. Handle broken glass carefully.",
            "metal": "Empty and rinse metal cans before placing them in metal recycling.",
            "paper": "Keep paper dry and free from food or oil contamination.",
            "plastic": "Check local recycling rules and rinse containers before recycling.",
            "trash": "This is residual waste. Check local disposal guidance."
        }
        return {
            "label": CLASS_NAMES[best].title(),
            "confidence": round(float(probs[best]) * 100, 2),
            "tip": tips[CLASS_NAMES[best]],
            "all_scores": [{"label": n.title(), "score": round(float(p) * 100, 2)} for n, p in zip(CLASS_NAMES, probs)]
        }
