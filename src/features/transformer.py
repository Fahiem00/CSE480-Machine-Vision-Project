"""
Method 2: Pretrained Transformer Backbone Feature Extractor.
Uses ImageNet-pretrained Swin-Tiny (torchvision.models.swin_t) as a frozen feature extractor.
No training or fine-tuning.
Extracts a 768-dimensional feature representation per image at 224x224 resolution.
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as T


# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class TransformerBackboneExtractor:
    """
    Frozen Vision Transformer feature extractor.
    Model: Swin-Tiny (SwinTransformer, torchvision.models.swin_t)
    Weights: Swin_T_Weights.IMAGENET1K_V1 (ImageNet-1k pretrained)
    Output: 768-dimensional feature vector per image.
    """

    def __init__(
        self,
        device: Optional[str] = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load pretrained Swin-Tiny model
        weights = models.Swin_T_Weights.DEFAULT
        self.model = models.swin_t(weights=weights)

        # Remove the classification head to extract penultimate features (768-d)
        self.model.head = torch.nn.Identity()
        self.model.to(self.device)
        self.model.eval()

        # Image preprocessing transform: Resize to 224x224, Convert to Tensor, ImageNet Normalize
        self.transform = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.feature_dim = 768
        self.model_name = "Swin-Tiny (torchvision.models.swin_t)"
        self.weights_name = str(weights)

    def extract_single(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """Extracts 768-d feature vector for a single RGB image."""
        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        else:
            pil_img = image.convert("RGB")

        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(tensor).cpu().numpy().squeeze(0)
        return feat.astype(np.float32)

    def extract_batch(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 64,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Extracts 768-d feature vectors for a list of images in batches.
        
        Returns:
            (N, 768) float32 numpy array.
        """
        all_features = []
        n_total = len(images)

        for i_start in range(0, n_total, batch_size):
            i_end = min(i_start + batch_size, n_total)
            batch_tensors = []
            for img in images[i_start:i_end]:
                if isinstance(img, np.ndarray):
                    pil_img = Image.fromarray(img.astype(np.uint8)).convert("RGB")
                else:
                    pil_img = img.convert("RGB")
                batch_tensors.append(self.transform(pil_img))

            batch_tensor = torch.stack(batch_tensors).to(self.device)
            with torch.no_grad():
                feats = self.model(batch_tensor).cpu().numpy()
            all_features.append(feats)

            if verbose and (i_end % (batch_size * 5) == 0 or i_end == n_total):
                print(f"Extracted backbone features: {i_end}/{n_total} images ({(i_end/n_total)*100:.1f}%)")

        return np.vstack(all_features).astype(np.float32)

    def get_feature_names(self) -> List[str]:
        return [f"backbone_swin_t_dim_{i}" for i in range(self.feature_dim)]
