#!/usr/bin/env python3
"""
Style Refinement Training — Stage 2 of Anime Style Encoder.

Two-stage fine-tuning:
  Stage A: Freeze ResNet50 backbone, train only projection head (5 epochs)
  Stage B: Unfreeze layer4 + projection head, freeze layer1-3 (15 epochs)

Objective: Reduce character leakage, enhance artist/style representation.
"""

import os
import sys
import time
import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False
    SummaryWriter = None

sys.path.insert(0, "/home/pp_a/hxh")
from artstyle_encoder.encoder import ArcFaceModel
from loss import CosineTripletLoss, CombinedLoss


# ═══════════════════════════════════════════════════════
# Model loading
# ═══════════════════════════════════════════════════════

def load_pretrained_encoder(checkpoint_path: str, device: str = "cuda"):
    """Load the ArcFace encoder from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    num_classes = ckpt["num_classes"]
    embedding_dim = ckpt.get("embedding_dim", 512)
    best_acc = ckpt.get("best_acc", ckpt.get("val_acc", "?"))

    model = ArcFaceModel(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        arcface_s=15.0,
        arcface_m=0.2,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"  num_classes={num_classes}, dim={embedding_dim}, best_acc={best_acc}")
    total = sum(p.numel() for p in model.parameters())
    print(f"  params: {total:,}")

    return model, ckpt


def freeze_backbone(model, freeze: bool = True):
    """Freeze/unfreeze the entire backbone."""
    for p in model.backbone.parameters():
        p.requires_grad = not freeze


def freeze_layers_1_3(model, freeze: bool = True):
    """Freeze layer1-3, keep layer4 trainable."""
    children = list(model.backbone.children())
    # children[0]=Conv2d, [1]=BN, [2]=ReLU, [3]=MaxPool
    # [4]=layer1, [5]=layer2, [6]=layer3, [7]=layer4
    layers_to_freeze = children[:7]  # 0-6 (Conv, BN, ReLU, MaxPool, layer1, layer2, layer3)
    for module in layers_to_freeze:
        for p in module.parameters():
            p.requires_grad = not freeze


def get_trainable_params(model):
    """Get trainable parameter groups."""
    projection_params = []
    layer4_params = []
    other_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("embedding"):
            projection_params.append(p)
        elif "backbone.7" in name:  # layer4
            layer4_params.append(p)
        else:
            other_params.append(p)

    return {
        "projection": projection_params,
        "layer4": layer4_params,
        "other": other_params,
    }


# ═══════════════════════════════════════════════════════
# Training functions
# ═══════════════════════════════════════════════════════

def forward_triplet(model, images_anchor, images_pos, images_neg, device):
    """Forward pass for triplet training."""
    # Forward all three through backbone + embedding
    with autocast(enabled=model.use_amp if hasattr(model, 'use_amp') else True):
        anchor_emb = model(images_anchor)  # [B, 512] L2-normalized
        pos_emb = model(images_pos)
        neg_emb = model(images_neg)
    return anchor_emb, pos_emb, neg_emb


def train_epoch(model, loader, criterion, optimizer, scaler, device, epoch, config):
    """Train one epoch."""
    model.train()
    total_loss = 0.0
    total_violations = 0
    n_batches = 0

    for batch_idx, (anchor_img, pos_img, neg_img) in enumerate(loader):
        anchor_img = anchor_img.to(device, non_blocking=True)
        pos_img = pos_img.to(device, non_blocking=True)
        neg_img = neg_img.to(device, non_blocking=True)

        # Forward: concat all 3 into one batch for memory efficiency
        B = anchor_img.size(0)
        all_imgs = torch.cat([anchor_img, pos_img, neg_img], dim=0)  # [3B, C, H, W]
        if config.get("use_amp", True):
            with autocast():
                all_emb = model(all_imgs)
        else:
            all_emb = model(all_imgs)
        anchor_emb, pos_emb, neg_emb = all_emb[:B], all_emb[B:2*B], all_emb[2*B:]

        # Loss
        loss, stats = criterion(anchor_emb, pos_emb, neg_emb)

        # Backward
        optimizer.zero_grad()
        if config.get("use_amp", True):
            scaler.scale(loss).backward()
            if config.get("grad_clip_norm", 0) > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    config["grad_clip_norm"]
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config.get("grad_clip_norm", 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    config["grad_clip_norm"]
                )
            optimizer.step()

        total_loss += stats["total_loss"]
        total_violations += stats.get("violations", 0)
        n_batches += 1

        if batch_idx % 50 == 0:
            cos_ap = stats.get("cos_ap_mean", 0)
            cos_an = stats.get("cos_an_mean", 0)
            print(f"  E{epoch:02d} [{batch_idx:4d}/{len(loader)}] "
                  f"loss={stats['total_loss']:.4f} "
                  f"cos_ap={cos_ap:.3f} cos_an={cos_an:.3f} "
                  f"viol={stats.get('violations', 0):.3f} "
                  f"Δ={cos_ap-cos_an:+.3f}")

    return {
        "loss": total_loss / max(n_batches, 1),
        "violation_rate": total_violations / max(n_batches, 1),
    }


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validation loop."""
    model.eval()
    total_loss = 0.0
    total_cos_ap = 0.0
    total_cos_an = 0.0
    n_batches = 0

    for anchor_img, pos_img, neg_img in loader:
        anchor_img = anchor_img.to(device)
        pos_img = pos_img.to(device)
        neg_img = neg_img.to(device)

        B = anchor_img.size(0)
        all_imgs = torch.cat([anchor_img, pos_img, neg_img], dim=0)
        all_emb = model(all_imgs)
        anchor_emb, pos_emb, neg_emb = all_emb[:B], all_emb[B:2*B], all_emb[2*B:]

        loss, stats = criterion(anchor_emb, pos_emb, neg_emb)
        total_loss += stats["total_loss"]
        total_cos_ap += stats.get("cos_ap_mean", 0)
        total_cos_an += stats.get("cos_an_mean", 0)
        n_batches += 1

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_cos_ap": total_cos_ap / max(n_batches, 1),
        "val_cos_an": total_cos_an / max(n_batches, 1),
    }


# ═══════════════════════════════════════════════════════
# Main training orchestrator
# ═══════════════════════════════════════════════════════

def setup_optimizer(model, stage_cfg):
    """Setup optimizer with per-group learning rates."""
    param_groups = get_trainable_params(model)

    groups = []
    if param_groups["projection"]:
        groups.append({
            "params": param_groups["projection"],
            "lr": stage_cfg.get("lr_projection", 1e-4),
        })
    if param_groups["layer4"]:
        groups.append({
            "params": param_groups["layer4"],
            "lr": stage_cfg.get("lr_layer4", 1e-5),
        })
    if param_groups["other"]:
        groups.append({
            "params": param_groups["other"],
            "lr": stage_cfg.get("lr_other", 0),
        })

    optimizer = torch.optim.AdamW(groups, weight_decay=stage_cfg.get("weight_decay", 1e-4))
    return optimizer


def run_training(config_path: str, stage: str = "all", dry_run: bool = False):
    """Main training function."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device(config.get("device", "cuda"))
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    log_dir = Path(config["training"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}") if HAS_TB else None

    # Load dataset (deferred import to avoid early module load issues)
    from dataset import make_loaders

    train_loader, val_loader, train_ds, val_ds = make_loaders(
        config["data"]["metadata_pkl"], config
    )

    stats = train_ds.get_statistics()
    print(f"\nDataset statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Load model
    model, ckpt = load_pretrained_encoder(config["model"]["checkpoint"], device)
    model.use_amp = config["training"].get("use_amp", True)

    # Verify embedding output
    print("\nVerifying embedding output...")
    dummy = torch.randn(4, 3, 384, 384).to(device)
    with torch.no_grad():
        emb = model(dummy)
    print(f"  Embedding shape: {emb.shape}")
    print(f"  L2 norm check: {emb.norm(dim=1).mean():.4f} (should be 1.0)")

    # Criterion
    trip_cfg = config.get("triplet", {})
    criterion = CombinedLoss(
        margin=trip_cfg.get("margin", 0.3),
        distance=trip_cfg.get("distance", "cosine"),
    )

    if dry_run:
        print("\n=== DRY RUN: testing 10 batches ===")
        model.train()
        for batch_idx, (a, p, n) in enumerate(train_loader):
            if batch_idx >= 10:
                break
            a, p, n = a.to(device), p.to(device), n.to(device)
            B = a.size(0)
            all_imgs = torch.cat([a, p, n], dim=0)
            all_emb = model(all_imgs)
            a_emb, p_emb, n_emb = all_emb[:B], all_emb[B:2*B], all_emb[2*B:]
            loss, s = criterion(a_emb, p_emb, n_emb)
            print(f"  Batch {batch_idx}: loss={s['total_loss']:.4f} "
                  f"cos_ap={s['cos_ap_mean']:.3f} cos_an={s['cos_an_mean']:.3f} "
                  f"Δ={s['cos_ap_mean']-s['cos_an_mean']:+.3f}")
            del a, p, n, all_imgs, all_emb, a_emb, p_emb, n_emb
            torch.cuda.empty_cache()
        print("Dry run successful! Ready for training.")
        return

    # ══════════════════════════
    # Stage A: Freeze backbone
    # ══════════════════════════
    if stage in ("a", "all"):
        stage_cfg = config["training"]["stage_a"]
        print(f"\n{'='*60}")
        print(f"STAGE A: Frozen backbone, train projection head")
        print(f"  Epochs: {stage_cfg['epochs']}, LR projection: {stage_cfg['lr_projection']}")
        print(f"{'='*60}")

        freeze_backbone(model, freeze=True)

        # Trainable param count
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable params: {trainable:,} / {sum(p.numel() for p in model.parameters()):,}")

        optimizer = setup_optimizer(model, stage_cfg)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=stage_cfg["epochs"]
        )
        scaler = GradScaler() if config["training"].get("use_amp", True) else None

        best_val_loss = float("inf")
        history_a = []

        for epoch in range(1, stage_cfg["epochs"] + 1):
            print(f"\n--- Stage A, Epoch {epoch}/{stage_cfg['epochs']} ---")
            train_metrics = train_epoch(
                model, train_loader, criterion, optimizer, scaler, device, epoch, config["training"]
            )
            val_metrics = validate(model, val_loader, criterion, device)

            scheduler.step()

            print(f"  Train loss: {train_metrics['loss']:.4f} | "
                  f"Val loss: {val_metrics['val_loss']:.4f} | "
                  f"Val cos_ap: {val_metrics['val_cos_ap']:.3f} | "
                  f"Val cos_an: {val_metrics['val_cos_an']:.3f}")

            history_a.append({**train_metrics, **val_metrics, "epoch": epoch})

            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                torch.save({
                    "epoch": epoch,
                    "stage": "a",
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                }, output_dir / "best_stage_a.pth")
                print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f})")

            if writer:
                writer.add_scalar("stage_a/train_loss", train_metrics["loss"], epoch)
                writer.add_scalar("stage_a/val_loss", val_metrics["val_loss"], epoch)
                writer.add_scalar("stage_a/val_cos_ap", val_metrics["val_cos_ap"], epoch)
                writer.add_scalar("stage_a/val_cos_an", val_metrics["val_cos_an"], epoch)

        # Save Stage A history
        with open(output_dir / "history_stage_a.json", "w") as f:
            json.dump(history_a, f, indent=2)

    # ══════════════════════════
    # Stage B: Unfreeze layer4
    # ══════════════════════════
    if stage in ("b", "all"):
        stage_cfg = config["training"]["stage_b"]
        print(f"\n{'='*60}")
        print(f"STAGE B: Unfreeze layer4 + projection head")
        print(f"  Epochs: {stage_cfg['epochs']}, LR projection: {stage_cfg['lr_projection']}, LR layer4: {stage_cfg['lr_layer4']}")
        print(f"{'='*60}")

        # Load best Stage A if exists
        stage_a_best = output_dir / "best_stage_a.pth"
        if stage_a_best.exists() and stage == "b":
            print(f"  Loading Stage A best from {stage_a_best}")
            ckpt_a = torch.load(stage_a_best, map_location=device)
            model.load_state_dict(ckpt_a["model_state_dict"])

        freeze_layers_1_3(model, freeze=True)  # Freeze layer1-3
        # Ensure layer4 and embedding are trainable
        children = list(model.backbone.children())
        layer4 = children[7]
        for p in layer4.parameters():
            p.requires_grad = True
        for p in model.embedding.parameters():
            p.requires_grad = True

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable params: {trainable:,} / {sum(p.numel() for p in model.parameters()):,}")

        optimizer = setup_optimizer(model, stage_cfg)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=stage_cfg["epochs"]
        )
        scaler = GradScaler() if config["training"].get("use_amp", True) else None

        best_val_loss = float("inf")
        history_b = []

        for epoch in range(1, stage_cfg["epochs"] + 1):
            print(f"\n--- Stage B, Epoch {epoch}/{stage_cfg['epochs']} ---")
            train_metrics = train_epoch(
                model, train_loader, criterion, optimizer, scaler, device, epoch, config["training"]
            )
            val_metrics = validate(model, val_loader, criterion, device)

            scheduler.step()

            print(f"  Train loss: {train_metrics['loss']:.4f} | "
                  f"Val loss: {val_metrics['val_loss']:.4f} | "
                  f"Val cos_ap: {val_metrics['val_cos_ap']:.3f} | "
                  f"Val cos_an: {val_metrics['val_cos_an']:.3f}")

            history_b.append({**train_metrics, **val_metrics, "epoch": epoch})

            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                torch.save({
                    "epoch": epoch,
                    "stage": "b",
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                }, output_dir / "best_stage_b.pth")
                print(f"  ✓ Best model saved (val_loss={best_val_loss:.4f})")

            if writer:
                writer.add_scalar("stage_b/train_loss", train_metrics["loss"], epoch)
                writer.add_scalar("stage_b/val_loss", val_metrics["val_loss"], epoch)
                writer.add_scalar("stage_b/val_cos_ap", val_metrics["val_cos_ap"], epoch)
                writer.add_scalar("stage_b/val_cos_an", val_metrics["val_cos_an"], epoch)

        # Save final refined checkpoint
        final_path = output_dir / "refined_checkpoint.pth"
        torch.save({
            "epoch": stage_cfg["epochs"],
            "stage": "b",
            "model_state_dict": model.state_dict(),
            "num_classes": config["model"]["num_classes"],
            "embedding_dim": config["model"]["embedding_dim"],
            "classes": ckpt.get("classes", []),
            "best_acc": ckpt.get("best_acc", None),
        }, final_path)
        print(f"\n✓ Final refined checkpoint saved to {final_path}")

        with open(output_dir / "history_stage_b.json", "w") as f:
            json.dump(history_b, f, indent=2)

    if writer:
        writer.close()
    print(f"\nTraining complete! Outputs in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Style Refinement Training")
    parser.add_argument("--config", default="style_refinement/config.yaml")
    parser.add_argument("--stage", default="all", choices=["a", "b", "all"])
    parser.add_argument("--dry-run", action="store_true", help="Test with 10 batches")
    args = parser.parse_args()

    run_training(args.config, args.stage, args.dry_run)
