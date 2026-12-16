import pytest

from app.services.classification import (
    _checkpoint_class_names,
    normalize_type_labels,
)


def test_normalize_type_labels_accepts_checkpoint_class_names() -> None:
    assert normalize_type_labels(["HOP", "VI", "VIEN"]) == ("hop", "vi", "vien")


def test_normalize_type_labels_rejects_an_unrelated_classifier() -> None:
    with pytest.raises(ValueError, match="exactly the classes"):
        normalize_type_labels(["PARACETAMOL", "IBUPROFEN", "ASPIRIN"])


def test_swin_checkpoint_reads_class_names_from_training_config() -> None:
    checkpoint = {
        "model_id": "swin_t",
        "config": {"CLASS_NAMES": ["HOP", "VI", "VIEN"]},
    }

    assert _checkpoint_class_names(checkpoint) == ["HOP", "VI", "VIEN"]
