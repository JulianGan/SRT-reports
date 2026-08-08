"""
Art style encoder — ResNet50 + ArcFace, 512-dim normalized embeddings.
Trained on 302 anime copyright/series tags from Danbooru2023 (~217K images).

Usage:
    encoder = StyleEncoder()
    emb = encoder.encode("image.webp")              # np.ndarray (512,)
    sim = encoder.similarity("a.webp", "b.webp")    # float
    results = encoder.search("query.webp", gallery, top_k=10)
"""

import math
from pathlib import Path
from typing import List, Union, Tuple, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models


# ══════════════════════════════════════════════
# Model architecture (must match training)
# ══════════════════════════════════════════════

class ArcFace(nn.Module):
    """ArcFace additive angular margin loss head."""

    def __init__(self, in_features: int, num_classes: int, s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, features: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        features = F.normalize(features)
        weights = F.normalize(self.weight)
        cosine = F.linear(features, weights)
        if labels is not None:
            sine = torch.sqrt(1.0 - cosine ** 2).clamp(0, 1)
            phi = cosine * self.cos_m - sine * self.sin_m
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.view(-1, 1), 1)
            output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
            output *= self.s
            return output
        return cosine


class ArcFaceModel(nn.Module):
    """ResNet50 backbone → 512-dim embedding → ArcFace head."""

    def __init__(self, num_classes: int, embedding_dim: int = 512,
                 arcface_s: float = 30.0, arcface_m: float = 0.5):
        super().__init__()
        backbone = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.arcface = ArcFace(embedding_dim, num_classes, s=arcface_s, m=arcface_m)

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None):
        features = self.backbone(x)
        embeddings = self.embedding(features)
        if labels is not None:
            logits = self.arcface(embeddings, labels)
            return logits, F.normalize(embeddings)
        return F.normalize(embeddings)


# ══════════════════════════════════════════════
# Style Encoder
# ══════════════════════════════════════════════

class StyleEncoder:
    """
    Anime art style similarity encoder.

    Extracts 512-dimensional L2-normalized embeddings from images.
    Embeddings can be compared via cosine similarity to measure
    stylistic similarity (same series/artist → high score).

    Args:
        checkpoint_path: Path to checkpoint .pth file.
                         Defaults to 'checkpoint.pth' in the package dir.
        device: 'cuda', 'cpu', or 'cuda:N'.
        image_size: Input resolution (default 384, matches training).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = "cuda",
        image_size: int = 384,
    ):
        if checkpoint_path is None:
            checkpoint_path = str(Path(__file__).parent / "checkpoint.pth")

        self.device = torch.device(
            device if (torch.cuda.is_available() and "cuda" in device) else "cpu"
        )
        self.image_size = image_size

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        num_classes = checkpoint["num_classes"]
        embedding_dim = checkpoint.get("embedding_dim", 512)

        # Build model
        self.model = ArcFaceModel(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            arcface_s=15.0,
            arcface_m=0.2,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # Class labels (302 copyright tags)
        self.classes: List[str] = checkpoint.get("classes", [])

        # Preprocessing — matches training validation transform
        self.transform = transforms.Compose([
            transforms.Resize(image_size + 16),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self._embedding_dim = embedding_dim
        self._num_classes = num_classes
        self._loaded = True

    @property
    def dim(self) -> int:
        """Dimension of output embeddings (512)."""
        return self._embedding_dim

    @property
    def num_classes(self) -> int:
        """Number of copyright classes the model was trained on (302)."""
        return self._num_classes

    # ── Single image ──────────────────────────

    @torch.no_grad()
    def encode(self, image: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
        """
        Extract a 512-dim L2-normalized style embedding from an image.

        Args:
            image: Path to image file, PIL Image, or RGB numpy array (H, W, 3).

        Returns:
            numpy array of shape (512,) — unit-norm embedding.
        """
        tensor = self._preprocess(image).unsqueeze(0).to(self.device)
        embedding = self.model(tensor)
        return embedding.cpu().numpy().astype(np.float32)[0]

    # ── Batch ─────────────────────────────────

    @torch.no_grad()
    def encode_batch(
        self,
        images: List[Union[str, Path, Image.Image]],
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Extract embeddings for multiple images.

        Args:
            images: List of paths or PIL Images.
            batch_size: GPU batch size.

        Returns:
            numpy array of shape (N, 512).
        """
        all_embeddings = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            tensors = [self._preprocess(img) for img in batch]
            stacked = torch.stack(tensors).to(self.device)
            embeddings = self.model(stacked)
            all_embeddings.append(embeddings.cpu().numpy().astype(np.float32))
        return np.concatenate(all_embeddings, axis=0)

    # ── Similarity ────────────────────────────

    def similarity(self, a: Union[str, Path, Image.Image],
                   b: Union[str, Path, Image.Image]) -> float:
        """
        Compute style similarity between two images.

        Returns:
            Cosine similarity in [0, 1]. Higher = more similar style.
        """
        emb_a = self.encode(a)
        emb_b = self.encode(b)
        return float(np.dot(emb_a, emb_b))

    # ── Search / Retrieval ────────────────────

    def search(
        self,
        query: Union[str, Path, Image.Image, np.ndarray],
        gallery: List[Union[str, Path, Image.Image]],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Find top-K most stylistically similar images from a gallery.

        Args:
            query: Query image (path, PIL Image, or pre-computed embedding).
            gallery: List of candidate images.
            top_k: Number of results.

        Returns:
            List of (gallery_index, similarity_score), sorted highest first.
        """
        if isinstance(query, np.ndarray):
            query_emb = query.astype(np.float32)
        else:
            query_emb = self.encode(query)

        gallery_embs = self.encode_batch(gallery)
        scores = np.dot(gallery_embs, query_emb)  # both L2-normalized

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices]

    def classify(self, image: Union[str, Path, Image.Image],
                 top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Predict copyright/series tags for an image.

        Args:
            image: Input image.
            top_k: Number of top predictions.

        Returns:
            List of (copyright_tag, confidence) sorted by confidence.
        """
        if not self.classes:
            raise RuntimeError("No class labels in checkpoint.")

        tensor = self._preprocess(image).unsqueeze(0).to(self.device)
        features = self.model.backbone(tensor)
        embeddings = self.model.embedding(features)
        logits = self.model.arcface(F.normalize(embeddings))

        probs = F.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probs, top_k, dim=1)

        results = []
        for i in range(top_k):
            idx = int(top_indices[0, i])
            results.append((self.classes[idx], float(top_probs[0, i])))
        return results

    # ── Internals ─────────────────────────────

    def _preprocess(self, image: Union[str, Path, Image.Image, np.ndarray]) -> torch.Tensor:
        """Load and preprocess an image to a tensor."""
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
        return self.transform(img)

    def __repr__(self) -> str:
        return f"StyleEncoder(classes={self._num_classes}, dim={self._embedding_dim}, device={self.device})"


# ══════════════════════════════════════════════
# Convenience function
# ══════════════════════════════════════════════

def load_encoder(checkpoint_path: Optional[str] = None,
                 device: str = "cuda") -> StyleEncoder:
    """Factory function — one-line load."""
    return StyleEncoder(checkpoint_path=checkpoint_path, device=device)
