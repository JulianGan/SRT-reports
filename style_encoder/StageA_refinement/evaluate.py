#!/usr/bin/env python3
"""
Style Refinement Evaluation.

Compares baseline vs refined checkpoint on retrieval metrics:
- Artist recall: % of top-k results sharing an artist with query
- Character leakage: % of top-k results sharing a character (want LOW)
- Copyright recall: % sharing copyright (reference)
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
sys.path.insert(0, "/home/pp_a/hxh")
from artstyle_encoder.encoder import ArcFaceModel, StyleEncoder
from tqdm import tqdm


def load_model(checkpoint_path: str, device: str = "cuda") -> ArcFaceModel:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ArcFaceModel(
        num_classes=ckpt["num_classes"],
        embedding_dim=ckpt.get("embedding_dim", 512),
        arcface_s=15.0,
        arcface_m=0.2,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def build_eval_sets(metadata_pkl: str, query_size: int = 1000, seed: int = 42):
    """Split metadata into query and gallery sets."""
    with open(metadata_pkl, "rb") as f:
        metadata = pickle.load(f)

    all_ids = list(metadata.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(all_ids)

    query_ids = all_ids[:query_size]
    gallery_ids = all_ids[query_size:]

    return metadata, query_ids, gallery_ids


def compute_embeddings(model, metadata, image_ids, device, batch_size=64):
    """Compute L2-normalized embeddings for given image IDs."""
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(400),
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    embeddings = np.zeros((len(image_ids), 512), dtype=np.float32)
    valid_mask = np.zeros(len(image_ids), dtype=bool)

    batch_images = []
    batch_indices = []
    for i, pid in enumerate(tqdm(image_ids, desc="Computing embeddings")):
        info = metadata[pid]
        try:
            img = Image.open(info["path"]).convert("RGB")
            tensor = transform(img)
            batch_images.append(tensor)
            batch_indices.append(i)
        except Exception:
            continue

        if len(batch_images) >= batch_size:
            stacked = torch.stack(batch_images).to(device)
            with torch.no_grad():
                emb = model(stacked).cpu().numpy()
            for j, idx in enumerate(batch_indices):
                embeddings[idx] = emb[j]
                valid_mask[idx] = True
            batch_images = []
            batch_indices = []

    # Final batch
    if batch_images:
        stacked = torch.stack(batch_images).to(device)
        with torch.no_grad():
            emb = model(stacked).cpu().numpy()
        for j, idx in enumerate(batch_indices):
            embeddings[idx] = emb[j]
            valid_mask[idx] = True

    return embeddings, valid_mask


def compute_retrieval_metrics(
    query_embs, gallery_embs, metadata, query_ids, gallery_ids,
    valid_query, valid_gallery, recall_k: List[int]
) -> Dict:
    """Compute retrieval metrics."""
    # Normalize
    query_embs = query_embs / (np.linalg.norm(query_embs, axis=1, keepdims=True) + 1e-8)
    gallery_embs = gallery_embs / (np.linalg.norm(gallery_embs, axis=1, keepdims=True) + 1e-8)

    # Similarity matrix: Q × G
    sim = query_embs @ gallery_embs.T  # [Q, G]

    metrics = defaultdict(list)
    max_k = max(recall_k)

    for i in tqdm(range(len(query_ids)), desc="Evaluating retrieval"):
        if not valid_query[i]:
            continue

        q_info = metadata[query_ids[i]]
        q_artists = set(q_info.get("artist_tags", []))
        q_chars = set(q_info.get("character_tags", []))
        q_cpr = q_info.get("copyright_class", "")

        if not q_artists:
            continue

        # Get top-k gallery indices
        top_indices = np.argsort(sim[i])[::-1][:max_k]

        for k in recall_k:
            top_k = top_indices[:k]
            hits_artist = 0
            hits_char = 0
            hits_cpr = 0
            valid_hits = 0

            for g_idx in top_k:
                if not valid_gallery[g_idx]:
                    continue
                valid_hits += 1
                g_info = metadata[gallery_ids[g_idx]]
                g_artists = set(g_info.get("artist_tags", []))
                g_chars = set(g_info.get("character_tags", []))

                if q_artists & g_artists:
                    hits_artist += 1
                if q_chars & g_chars:
                    hits_char += 1
                if q_cpr and g_info.get("copyright_class") == q_cpr:
                    hits_cpr += 1

            if valid_hits > 0:
                metrics[f"artist_recall@{k}"].append(hits_artist / k)
                metrics[f"character_leakage@{k}"].append(hits_char / k)
                metrics[f"copyright_recall@{k}"].append(hits_cpr / k)

    # Aggregate
    results = {}
    for key, values in sorted(metrics.items()):
        results[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "median": float(np.median(values)),
        }

    return results


def run_evaluation(baseline_path: str, refined_path: str, metadata_pkl: str,
                   query_size: int = 1000, recall_k: List[int] = [1, 5, 10, 20, 50],
                   device: str = "cuda"):
    """Run full evaluation: baseline vs refined."""
    print(f"\n{'='*70}")
    print("STYLE REFINEMENT EVALUATION")
    print(f"{'='*70}")

    # Build eval sets
    print("\n[1/4] Building evaluation sets...")
    metadata, query_ids, gallery_ids = build_eval_sets(metadata_pkl, query_size)
    print(f"  Query: {len(query_ids)}, Gallery: {len(gallery_ids)}")

    results_all = {}

    for name, ckpt_path in [("baseline", baseline_path), ("refined", refined_path)]:
        if not os.path.exists(ckpt_path):
            print(f"\n  ⚠ {name} checkpoint not found: {ckpt_path}")
            continue

        print(f"\n[{name.upper()}] Loading: {ckpt_path}")
        model = load_model(ckpt_path, device)

        # Compute embeddings
        print(f"  Computing query embeddings...")
        q_embs, q_valid = compute_embeddings(model, metadata, query_ids, device)
        print(f"  Computing gallery embeddings...")
        g_embs, g_valid = compute_embeddings(model, metadata, gallery_ids, device)

        print(f"  Valid query: {q_valid.sum()}/{len(query_ids)}, "
              f"Valid gallery: {g_valid.sum()}/{len(gallery_ids)}")

        # Compute metrics
        print("  Computing retrieval metrics...")
        metrics = compute_retrieval_metrics(
            q_embs, g_embs, metadata, query_ids, gallery_ids,
            q_valid, g_valid, recall_k
        )
        results_all[name] = metrics

    # Print comparison
    print(f"\n{'='*70}")
    print("RETRIEVAL COMPARISON: Baseline vs Refined")
    print(f"{'='*70}")
    print(f"{'Metric':<30} {'Baseline':>10} {'Refined':>10} {'Change':>10}")
    print("-" * 70)

    for key in sorted(results_all.get("baseline", {}).keys()):
        base_val = results_all["baseline"].get(key, {}).get("mean", 0)
        ref_val = results_all.get("refined", {}).get(key, {}).get("mean", 0)
        if ref_val:
            change = ref_val - base_val
            direction = "⬆️" if ("artist" in key or "copyright" in key) else "⬇️"
            if "leakage" in key:
                direction = "⬆️ BAD" if change > 0 else "⬇️ GOOD"
            print(f"{key:<30} {base_val:>10.4f} {ref_val:>10.4f} {change:>+10.4f} {direction}")
        else:
            print(f"{key:<30} {base_val:>10.4f} {'N/A':>10}")

    print("-" * 70)

    # Summary
    if "baseline" in results_all and "refined" in results_all:
        # Artist improvement
        base_artist = np.mean([results_all["baseline"][k]["mean"]
                               for k in results_all["baseline"] if "artist_recall" in k])
        ref_artist = np.mean([results_all["refined"][k]["mean"]
                              for k in results_all["refined"] if "artist_recall" in k])
        # Character reduction
        base_char = np.mean([results_all["baseline"][k]["mean"]
                             for k in results_all["baseline"] if "character_leakage" in k])
        ref_char = np.mean([results_all["refined"][k]["mean"]
                            for k in results_all["refined"] if "character_leakage" in k])

        print(f"\n  Artist Recall (avg): {base_artist:.4f} → {ref_artist:.4f} (Δ={ref_artist-base_artist:+.4f})")
        print(f"  Character Leakage (avg): {base_char:.4f} → {ref_char:.4f} (Δ={ref_char-base_char:+.4f})")
        print(f"  Style-Character Gap: baseline={base_artist-base_char:+.4f}, refined={ref_artist-ref_char:+.4f}")

    # Save results
    output_path = Path(metadata_pkl).parent.parent / "style_refinement" / "evaluation_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results_all, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return results_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate style refinement")
    parser.add_argument("--baseline", default="/home/pp_a/hxh/artstyle_encoder/checkpoint.pth")
    parser.add_argument("--refined", default="/home/pp_a/hxh/style_refinement/checkpoints/refined_checkpoint.pth")
    parser.add_argument("--metadata", default="/home/pp_a/hxh/pair_audit/image_metadata.pkl")
    parser.add_argument("--query-size", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_evaluation(
        args.baseline, args.refined, args.metadata,
        query_size=args.query_size, device=args.device,
    )
