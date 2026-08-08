"""
Triplet loss with cosine distance for style embedding refinement.

L_triplet = max(0, d(anchor, positive) - d(anchor, negative) + margin)
where d(a,b) = 1 - cosine_similarity(a,b)  or  euclidean_squared
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineTripletLoss(nn.Module):
    """
    Triplet loss using cosine distance.

    d(a, b) = 1 - cos(a, b)  ∈ [0, 2]

    Loss = max(0, d(anchor, pos) - d(anchor, neg) + margin)

    For L2-normalized embeddings, cosine_distance = 2 * (1 - dot_product)
    """

    def __init__(self, margin: float = 0.3, reduction: str = "mean"):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: L2-normalized embeddings [B, D]
            positive: L2-normalized embeddings [B, D]
            negative: L2-normalized embeddings [B, D]

        Returns:
            loss, triplet_stats dict
        """
        # Cosine distance: 1 - dot_product (since vectors are already L2-normalized)
        d_ap = 1.0 - (anchor * positive).sum(dim=1)  # [B]
        d_an = 1.0 - (anchor * negative).sum(dim=1)  # [B]

        loss = F.relu(d_ap - d_an + self.margin)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        with torch.no_grad():
            stats = {
                "triplet_loss": loss.item(),
                "d_ap_mean": d_ap.mean().item(),
                "d_an_mean": d_an.mean().item(),
                "cos_ap_mean": (1.0 - d_ap).mean().item(),
                "cos_an_mean": (1.0 - d_an).mean().item(),
                "margin": self.margin,
                "violations": (d_ap > d_an).float().mean().item(),
                "hard_triplets": (loss > 0).float().mean().item() if self.reduction != "sum" else 0,
            }

        return loss, stats


class EuclideanTripletLoss(nn.Module):
    """Triplet loss with Euclidean distance."""

    def __init__(self, margin: float = 0.5, reduction: str = "mean"):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, anchor, positive, negative):
        d_ap = ((anchor - positive) ** 2).sum(dim=1)  # [B]
        d_an = ((anchor - negative) ** 2).sum(dim=1)  # [B]

        loss = F.relu(d_ap - d_an + self.margin)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        with torch.no_grad():
            stats = {
                "triplet_loss": loss.item(),
                "d_ap_mean": d_ap.mean().item(),
                "d_an_mean": d_an.mean().item(),
                "margin": self.margin,
                "violations": (d_ap > d_an).float().mean().item(),
            }

        return loss, stats


class CombinedLoss(nn.Module):
    """
    Combined loss for style refinement:
    L = w_triplet * TripletLoss + w_arcface * ArcFaceLoss

    Currently implements triplet-only mode since ArcFace head loading is complex.
    """

    def __init__(self, margin: float = 0.3, distance: str = "cosine",
                 w_triplet: float = 1.0, w_arcface: float = 0.0):
        super().__init__()
        self.w_triplet = w_triplet
        self.w_arcface = w_arcface

        if distance == "cosine":
            self.triplet = CosineTripletLoss(margin=margin)
        else:
            self.triplet = EuclideanTripletLoss(margin=margin)

        self.arcface = None  # Not used in initial version

    def forward(self, anchor_emb, pos_emb, neg_emb, arcface_logits=None, labels=None):
        trip_loss, trip_stats = self.triplet(anchor_emb, pos_emb, neg_emb)
        total = self.w_triplet * trip_loss

        stats = dict(trip_stats)
        stats["total_loss"] = total.item()

        if self.w_arcface > 0 and self.arcface is not None and arcface_logits is not None and labels is not None:
            arc_loss = self.arcface(arcface_logits, labels)
            total = total + self.w_arcface * arc_loss
            stats["arcface_loss"] = arc_loss.item() if isinstance(arc_loss, torch.Tensor) else arc_loss

        return total, stats


class OnlineTripletMiner:
    """
    Online hard triplet mining within a batch.

    Given a batch of embeddings and their metadata (artist, character),
    finds the hardest positive and negative for each anchor.

    This is more efficient than pre-sampled triplets because it considers
    all possible pairs within the batch.
    """

    def __init__(self, margin: float = 0.3):
        self.margin = margin

    def mine_triplets(self, embeddings, metadata_list):
        """
        Args:
            embeddings: [B, D] L2-normalized
            metadata_list: list of dicts with 'artist' and 'character' keys

        Returns:
            anchor_indices, positive_indices, negative_indices
        """
        B = embeddings.size(0)
        device = embeddings.device

        # Compute pairwise cosine similarity matrix [B, B]
        sim_matrix = embeddings @ embeddings.T

        anchors = []
        positives = []
        negatives = []

        for i in range(B):
            artists_i = set(metadata_list[i].get("artist_tags", []))
            chars_i = set(metadata_list[i].get("character_tags", []))
            if not artists_i:
                continue

            # Find positives: same artist, different character
            pos_candidates = []
            neg_char_candidates = []
            neg_random_candidates = []

            for j in range(B):
                if i == j:
                    continue
                artists_j = set(metadata_list[j].get("artist_tags", []))
                chars_j = set(metadata_list[j].get("character_tags", []))

                if artists_i & artists_j:
                    if chars_i and chars_j and not (chars_i & chars_j):
                        pos_candidates.append(j)
                elif chars_i and chars_j and (chars_i & chars_j):
                    neg_char_candidates.append(j)
                elif not (artists_i & artists_j) and not (chars_i & chars_j):
                    neg_random_candidates.append(j)

            if not pos_candidates:
                continue

            # Choose hardest positive (lowest similarity = hardest to pull together)
            pos_sims = sim_matrix[i, pos_candidates]
            hardest_pos = pos_candidates[pos_sims.argmin().item()]

            # Choose hardest negative (highest similarity = hardest to push apart)
            all_neg_candidates = neg_char_candidates + neg_random_candidates
            if not all_neg_candidates:
                continue

            neg_sims = sim_matrix[i, all_neg_candidates]
            hardest_neg = all_neg_candidates[neg_sims.argmax().item()]

            anchors.append(i)
            positives.append(hardest_pos)
            negatives.append(hardest_neg)

        if not anchors:
            return None, None, None

        return (
            torch.tensor(anchors, device=device),
            torch.tensor(positives, device=device),
            torch.tensor(negatives, device=device),
        )
