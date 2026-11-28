
import sys
from pathlib import Path

import torch

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.model import create_model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINTS = {
    "exp01": ROOT_DIR / "checkpoints" / "best_model.pth",
    "exp02": ROOT_DIR / "checkpoints" / "exp02_best_model.pth",
    "exp03": ROOT_DIR / "checkpoints" / "exp03_best_model.pth",
}

MODEL_INFO = {
    "exp01": {
        "name": "Experiment 01 - Baseline",
        "miou": 34.7134,
        "pixel_accuracy": 88.9206,
        "normalized": False,
    },
    "exp02": {
        "name": "Experiment 02 - Augmentation",
        "miou": 33.5965,
        "pixel_accuracy": 88.6901,
        "normalized": True,
    },
    "exp03": {
        "name": "Experiment 03 - Class Weighted Loss",
        "miou": 37.3366,
        "pixel_accuracy": 87.4565,
        "normalized": True,
    },
}


class ModelManager:
    def __init__(self):
        self.models = {}
        self.active_model = "exp03"

    def load_model(self, model_id):
        if model_id not in CHECKPOINTS:
            raise ValueError(f"Unknown model: {model_id}")

        if model_id in self.models:
            return self.models[model_id]

        checkpoint_path = CHECKPOINTS[model_id]

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        model = create_model(num_classes=31)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint.get("model", checkpoint)
        )

        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        self.models[model_id] = model

        print(f"[OK] Loaded {model_id} on {DEVICE}")

        return model

    def get_model(self, model_id=None):
        if model_id is None:
            model_id = self.active_model

        model = self.load_model(model_id)
        self.active_model = model_id

        return model

    def get_models_info(self):
        return {
            model_id: {
                **info,
                "loaded": model_id in self.models,
            }
            for model_id, info in MODEL_INFO.items()
        }


model_manager = ModelManager()
