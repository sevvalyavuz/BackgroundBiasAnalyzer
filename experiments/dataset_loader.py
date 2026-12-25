
from pathlib import Path
import random

from torchvision.datasets import ImageFolder


IMAGENETTE_LABELS = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}


# Imagenette sınıflarının ImageNet-1K indeksleri
IMAGENETTE_IMAGENET_INDICES = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}


def load_imagenette_samples(
    dataset_path,
    samples_per_class=10,
    seed=42,
):
    val_path = Path(dataset_path) / "val"

    if not val_path.exists():
        raise FileNotFoundError(
            f"Doğrulama klasörü bulunamadı: {val_path}"
        )

    dataset = ImageFolder(root=str(val_path))

    rng = random.Random(seed)
    selected_samples = []

    for class_id in dataset.classes:
        class_samples = [
            sample
            for sample in dataset.samples
            if Path(sample[0]).parent.name == class_id
        ]

        if not class_samples:
            continue

        selected = rng.sample(
            class_samples,
            min(samples_per_class, len(class_samples)),
        )

        for image_path, _ in selected:
            selected_samples.append({
                "image_path": image_path,
                "class_id": class_id,
                "label": IMAGENETTE_LABELS[class_id],
                "imagenet_index": IMAGENETTE_IMAGENET_INDICES[class_id],
                "image_id": Path(image_path).relative_to(val_path).as_posix(),
            })

    return selected_samples
