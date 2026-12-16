from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.schemas.prediction import Classification


TYPE_LABELS = ("hop", "vi", "vien")


def normalize_type_labels(class_names: list[str]) -> tuple[str, ...]:
    labels = tuple(name.strip().casefold() for name in class_names)
    if len(labels) != len(TYPE_LABELS) or set(labels) != set(TYPE_LABELS):
        raise ValueError(
            "The classifier checkpoint must contain exactly the classes "
            f"{TYPE_LABELS}; found {class_names!r}."
        )
    return labels


def _checkpoint_class_names(checkpoint: dict) -> list[str] | None:
    class_names = checkpoint.get("class_names")
    if class_names is None:
        config = checkpoint.get("config")
        if isinstance(config, dict):
            class_names = config.get("CLASS_NAMES")
    if isinstance(class_names, list) and all(
        isinstance(name, str) for name in class_names
    ):
        return class_names
    return None


@dataclass(frozen=True)
class MedicineTypeClassifier:
    model_path: Path

    def __post_init__(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Medicine type classifier was not found: {self.model_path}. "
                "Set TYPE_MODEL_PATH to a supported classifier checkpoint."
            )
        try:
            import torch
            from torchvision import models, transforms
            from torchvision.transforms import InterpolationMode
        except ImportError as error:
            raise RuntimeError(
                'Medicine type classification requires: pip install -e ".[ml]"'
            ) from error

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Classifier checkpoint must be a mapping.")
        model_id = checkpoint.get("model_id", "convnext_tiny")
        raw_class_names = _checkpoint_class_names(checkpoint)
        state_dict = checkpoint.get("model_state_dict")
        if raw_class_names is None:
            raise ValueError("Classifier checkpoint is missing its class names.")
        if not isinstance(state_dict, dict):
            raise ValueError("Classifier checkpoint is missing model_state_dict.")
        labels = normalize_type_labels(raw_class_names)

        if model_id == "convnext_tiny":
            model = models.convnext_tiny(weights=None)
            model.classifier[2] = torch.nn.Linear(
                model.classifier[2].in_features, len(labels)
            )
        elif model_id == "swin_t":
            model = models.swin_t(weights=None)
            model.head = torch.nn.Linear(model.head.in_features, len(labels))
        else:
            raise ValueError(
                "Unsupported classifier model_id. Expected 'convnext_tiny' "
                f"or 'swin_t'; found {model_id!r}."
            )
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()

        config = checkpoint.get("config")
        configured_image_size = (
            config.get("IMAGE_SIZE", 224) if isinstance(config, dict) else 224
        )
        image_size = int(checkpoint.get("image_size", configured_image_size))
        mean = checkpoint.get("mean", (0.485, 0.456, 0.406))
        std = checkpoint.get("std", (0.229, 0.224, 0.225))
        transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(
                    int(round(image_size * 256 / 224)),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        object.__setattr__(self, "_torch", torch)
        object.__setattr__(self, "_device", device)
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_transform", transform)
        object.__setattr__(self, "_labels", labels)

    def classify(self, crop: np.ndarray) -> Classification:
        if crop.size == 0:
            raise ValueError("Cannot classify an empty crop.")
        rgb_crop = crop[:, :, ::-1].copy()
        tensor = self._transform(rgb_crop).unsqueeze(0).to(self._device)
        with self._torch.inference_mode():
            probabilities = self._torch.softmax(self._model(tensor), dim=1)
            confidence, index = self._torch.max(probabilities, dim=1)
        return Classification(
            label=self._labels[int(index.item())],
            confidence=float(confidence.item()),
        )
