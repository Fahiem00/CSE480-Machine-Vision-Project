"""
Dataset loader and metadata definitions for Oxford-IIIT Pet.
"""

import os
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from PIL import Image

# 37 breed names mapped by 1-based class ID as given in the Oxford-IIIT Pet dataset
ID_TO_BREED: Dict[int, str] = {
    1: "Abyssinian",
    2: "american_bulldog",
    3: "american_pit_bull_terrier",
    4: "basset_hound",
    5: "beagle",
    6: "Bengal",
    7: "Birman",
    8: "Bombay",
    9: "boxer",
    10: "British_Shorthair",
    11: "chihuahua",
    12: "Egyptian_Mau",
    13: "english_cocker_spaniel",
    14: "english_setter",
    15: "german_shorthaired",
    16: "great_pyrenees",
    17: "havanese",
    18: "japanese_chin",
    19: "keeshond",
    20: "leonberger",
    21: "Maine_Coon",
    22: "miniature_pinscher",
    23: "newfoundland",
    24: "Persian",
    25: "pomeranian",
    26: "pug",
    27: "Ragdoll",
    28: "Russian_Blue",
    29: "saint_bernard",
    30: "samoyed",
    31: "scottish_terrier",
    32: "shiba_inu",
    33: "Siamese",
    34: "Sphynx",
    35: "staffordshire_bull_terrier",
    36: "wheaten_terrier",
    37: "yorkshire_terrier",
}

BREED_TO_ID: Dict[str, int] = {v: k for k, v in ID_TO_BREED.items()}

# Species: 1 = Cat, 2 = Dog (based on Oxford Pet annotations: 1st letter capital is Cat, lowercase is Dog)
ID_TO_SPECIES: Dict[int, str] = {
    cid: ("Cat" if breed[0].isupper() else "Dog")
    for cid, breed in ID_TO_BREED.items()
}

BREED_NAMES: List[str] = [ID_TO_BREED[i] for i in range(1, 38)]


class OxfordPetDataset:
    """
    Dataset wrapper for Oxford-IIIT Pet dataset.
    
    Treats the dataset directory as strictly READ-ONLY.
    Provides image arrays, trimap masks, and metadata.
    """

    def __init__(
        self,
        dataset_dir: str = "Dataset/oxford-iiit-pet",
        split_items: Optional[List[Dict[str, Any]]] = None,
    ):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.images_dir = os.path.join(self.dataset_dir, "images")
        self.annotations_dir = os.path.join(self.dataset_dir, "annotations")
        self.trimaps_dir = os.path.join(self.annotations_dir, "trimaps")

        if not os.path.isdir(self.images_dir):
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not os.path.isdir(self.annotations_dir):
            raise FileNotFoundError(f"Annotations directory not found: {self.annotations_dir}")

        if split_items is not None:
            self.items = list(split_items)
        else:
            self.items = self._load_all_items()

        self._index_by_name = {item["image_name"]: idx for idx, item in enumerate(self.items)}

    def _load_all_items(self) -> List[Dict[str, Any]]:
        list_file = os.path.join(self.annotations_dir, "list.txt")
        if not os.path.isfile(list_file):
            raise FileNotFoundError(f"list.txt not found at: {list_file}")

        items = []
        with open(list_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                img_name = parts[0]
                class_id = int(parts[1])
                species_id = int(parts[2])
                breed_id = int(parts[3])

                breed_name = ID_TO_BREED.get(class_id, "_".join(img_name.split("_")[:-1]))
                species = "Cat" if species_id == 1 else "Dog"

                items.append({
                    "image_name": img_name,
                    "class_id": class_id,
                    "species_id": species_id,
                    "breed_id": breed_id,
                    "breed_name": breed_name,
                    "species": species,
                    "image_path": os.path.join(self.images_dir, f"{img_name}.jpg"),
                    "trimap_path": os.path.join(self.trimaps_dir, f"{img_name}.png"),
                })
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]

    def get_by_name(self, image_name: str) -> Dict[str, Any]:
        idx = self._index_by_name[image_name]
        return self.items[idx]

    def load_image(self, idx_or_name: Any) -> np.ndarray:
        """
        Loads the image as a uint8 RGB numpy array of shape (H, W, 3).
        Converts non-RGB (e.g. RGBA) to RGB.
        """
        item = self.items[idx_or_name] if isinstance(idx_or_name, int) else self.get_by_name(idx_or_name)
        img_path = item["image_path"]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            return np.array(rgb_img, dtype=np.uint8)

    def load_trimap(self, idx_or_name: Any) -> np.ndarray:
        """
        Loads the trimap mask as a uint8 numpy array of shape (H, W).
        Values are:
            1 = Foreground (pet)
            2 = Background
            3 = Border / Contour
        """
        item = self.items[idx_or_name] if isinstance(idx_or_name, int) else self.get_by_name(idx_or_name)
        trimap_path = item["trimap_path"]
        with Image.open(trimap_path) as mask:
            return np.array(mask, dtype=np.uint8)

    def get_labels(self) -> np.ndarray:
        """Returns 1-based class IDs for all items as a 1D int array."""
        return np.array([item["class_id"] for item in self.items], dtype=np.int64)

    def get_image_names(self) -> List[str]:
        return [item["image_name"] for item in self.items]
