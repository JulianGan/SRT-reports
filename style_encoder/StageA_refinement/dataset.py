"""
Triplet dataset for style refinement training.

Builds triplets (anchor, positive, negative) from Danbooru metadata:
  - Positive: same artist, different character
  - Hard negative: same character, different artist
  - Random negative: all different
"""

import os
import pickle
import random
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Tuple, List, Dict, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


class StyleTripletDataset(Dataset):
    """
    Online triplet sampling dataset.
    Each __getitem__ returns (anchor_img, positive_img, negative_img, metadata_dict).
    """

    def __init__(
        self,
        metadata_pkl: str,
        split: str = "train",
        image_size: int = 384,
        seed: int = 42,
        min_artist_images: int = 2,
        min_character_images: int = 2,
        train_split: float = 0.85,
    ):
        self.image_size = image_size
        self.split = split

        # Load metadata
        with open(metadata_pkl, "rb") as f:
            all_metadata = pickle.load(f)

        # Build split: split by artist to avoid leakage
        artist_to_ids = defaultdict(list)
        for pid, info in all_metadata.items():
            for artist in info.get("artist_tags", []):
                artist_to_ids[artist].append(pid)

        random.seed(seed)
        train_ids = set()
        val_ids = set()
        for artist, ids in artist_to_ids.items():
            ids = list(set(ids))
            random.shuffle(ids)
            n_train = max(1, int(len(ids) * train_split))
            for pid in ids[:n_train]:
                train_ids.add(pid)
            for pid in ids[n_train:]:
                val_ids.add(pid)

        # Also include images without artist tags in train
        for pid, info in all_metadata.items():
            if not info.get("artist_tags"):
                train_ids.add(pid)

        split_ids = train_ids if split == "train" else val_ids
        self.metadata = {pid: all_metadata[pid] for pid in split_ids if pid in all_metadata}

        print(f"  [{split}] {len(self.metadata):,} images from {len(all_metadata):,} total")

        # Build indices
        self._build_indices()

        # Preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(image_size + 16),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Sampling probabilities
        self.sample_weights = {
            "artist_pos": 0.50,
            "char_hard": 0.25,
            "random_neg": 0.25,
        }

    def _build_indices(self):
        """Build inverted indices for efficient sampling."""
        # artist -> list of post_ids
        self.artist_to_ids = defaultdict(list)
        # character -> list of post_ids
        self.char_to_ids = defaultdict(list)
        # All valid IDs
        self.all_ids = []

        for pid, info in self.metadata.items():
            self.all_ids.append(pid)
            for artist in info.get("artist_tags", []):
                self.artist_to_ids[artist].append(pid)
            for char in info.get("character_tags", []):
                self.char_to_ids[char].append(pid)

        # Only keep artists/characters with >= K images
        self.valid_artists = {a: ids for a, ids in self.artist_to_ids.items()
                              if len(ids) >= 2}
        self.valid_chars = {c: ids for c, ids in self.char_to_ids.items()
                            if len(ids) >= 2}

        # Build post_id -> artist/character set cache for fast checking
        self._artist_set = {}
        self._char_set = {}
        for pid, info in self.metadata.items():
            self._artist_set[pid] = set(info.get("artist_tags", []))
            self._char_set[pid] = set(info.get("character_tags", []))

        print(f"    Valid artists: {len(self.valid_artists)}, "
              f"Valid characters: {len(self.valid_chars)}, "
              f"Total images: {len(self.all_ids)}")

    def _sample_artist_positive(self, anchor_id: int) -> Optional[int]:
        """Find an image with shared artist but different character."""
        anchor_artists = self._artist_set.get(anchor_id, set())
        anchor_chars = self._char_set.get(anchor_id, set())
        if not anchor_artists:
            return None

        artist = random.choice(list(anchor_artists))
        candidates = self.artist_to_ids.get(artist, [])
        candidates = [pid for pid in candidates
                      if pid != anchor_id
                      and not (self._char_set.get(pid, set()) & anchor_chars)]
        return random.choice(candidates) if candidates else None

    def _sample_character_hard_neg(self, anchor_id: int) -> Optional[int]:
        """Find an image with shared character but different artist."""
        anchor_chars = self._char_set.get(anchor_id, set())
        anchor_artists = self._artist_set.get(anchor_id, set())
        if not anchor_chars:
            return None

        char = random.choice(list(anchor_chars))
        candidates = self.char_to_ids.get(char, [])
        candidates = [pid for pid in candidates
                      if pid != anchor_id
                      and not (self._artist_set.get(pid, set()) & anchor_artists)]
        return random.choice(candidates) if candidates else None

    def _sample_random_neg(self, anchor_id: int) -> int:
        """Random image with different artist and character."""
        for _ in range(50):
            neg = random.choice(self.all_ids)
            if neg == anchor_id:
                continue
            if (self._artist_set.get(neg, set()) & self._artist_set.get(anchor_id, set())):
                continue
            if (self._char_set.get(neg, set()) & self._char_set.get(anchor_id, set())):
                continue
            return neg
        return random.choice([x for x in self.all_ids if x != anchor_id])

    def __len__(self):
        return len(self.all_ids)

    def __getitem__(self, idx: int):
        anchor_id = self.all_ids[idx]
        anchor_info = self.metadata[anchor_id]

        # Decide pair type
        r = random.random()
        if r < self.sample_weights["artist_pos"]:
            pos_id = self._sample_artist_positive(anchor_id)
            pair_type = "artist_pos"
        else:
            pos_id = self._sample_artist_positive(anchor_id)  # fallback
            pair_type = "artist_pos"

        if pos_id is None:
            # Fallback: any image with shared artist (may share character)
            anchor_artists = self._artist_set.get(anchor_id, set())
            if anchor_artists:
                artist = random.choice(list(anchor_artists))
                others = [p for p in self.artist_to_ids[artist] if p != anchor_id]
                pos_id = random.choice(others) if others else random.choice([x for x in self.all_ids if x != anchor_id])
            else:
                pos_id = random.choice([x for x in self.all_ids if x != anchor_id])

        # Negative
        r2 = random.random()
        if r2 < self.sample_weights["char_hard"]:
            neg_id = self._sample_character_hard_neg(anchor_id)
            neg_type = "char_hard" if neg_id else "random"
        else:
            neg_id = None
            neg_type = "random"

        if neg_id is None:
            neg_id = self._sample_random_neg(anchor_id)
            neg_type = "random"

        # Load images
        anchor_img = self._load_image(anchor_info["path"])
        pos_img = self._load_image(self.metadata[pos_id]["path"])
        neg_img = self._load_image(self.metadata[neg_id]["path"])

        meta = {
            "anchor_id": anchor_id,
            "positive_id": pos_id,
            "negative_id": neg_id,
            "pair_type": pair_type,
            "neg_type": neg_type,
            "anchor_artist": list(self._artist_set.get(anchor_id, set())),
            "pos_artist": list(self._artist_set.get(pos_id, set())),
            "neg_artist": list(self._artist_set.get(neg_id, set())),
            "anchor_char": list(self._char_set.get(anchor_id, set())),
            "pos_char": list(self._char_set.get(pos_id, set())),
            "neg_char": list(self._char_set.get(neg_id, set())),
        }

        return anchor_img, pos_img, neg_img

    def _load_image(self, path: str) -> torch.Tensor:
        try:
            img = Image.open(path).convert("RGB")
            return self.transform(img)
        except Exception:
            return torch.zeros(3, self.image_size, self.image_size)

    def get_statistics(self) -> Dict:
        return {
            "num_images": len(self.all_ids),
            "num_valid_artists": len(self.valid_artists),
            "num_valid_characters": len(self.valid_chars),
            "artist_images_mean": np.mean([len(v) for v in self.valid_artists.values()]) if self.valid_artists else 0,
            "char_images_mean": np.mean([len(v) for v in self.valid_chars.values()]) if self.valid_chars else 0,
        }


def make_loaders(metadata_pkl: str, config: dict):
    """Create train/val dataloaders from config."""
    data_cfg = config["data"]
    train_cfg = config["training"]["stage_a"]  # default

    train_ds = StyleTripletDataset(
        metadata_pkl=metadata_pkl,
        split="train",
        image_size=data_cfg["image_size"],
        seed=config["training"]["seed"],
        min_artist_images=data_cfg.get("min_artist_images", 2),
        min_character_images=data_cfg.get("min_character_images", 2),
        train_split=data_cfg.get("train_split", 0.85),
    )

    val_ds = StyleTripletDataset(
        metadata_pkl=metadata_pkl,
        split="val",
        image_size=data_cfg["image_size"],
        seed=config["training"]["seed"],
        min_artist_images=data_cfg.get("min_artist_images", 2),
        min_character_images=data_cfg.get("min_character_images", 2),
        train_split=data_cfg.get("train_split", 0.85),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=config["training"].get("num_workers", 8),
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=config["training"].get("num_workers", 4),
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader, train_ds, val_ds
