#!/usr/bin/env python3
"""Hourly retrieval evaluation for style refinement checkpoints."""
import sys, os, pickle, json, time
from datetime import datetime
sys.path.insert(0, '/home/pp_a/hxh')
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from artstyle_encoder.encoder import ArcFaceModel

RESULTS_DIR = '/home/pp_a/hxh/style_refinement/hourly_evals'
QUERY_ID = 5060195  # sugimori_ken / sabrina (pokemon)
GALLERY_SIZE = 5000
SEED = 42

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ArcFaceModel(num_classes=302, embedding_dim=512, arcface_s=15.0, arcface_m=0.2).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    stage = ckpt.get('stage', '?')
    epoch = ckpt.get('epoch', '?')
    val_loss = ckpt.get('val_loss', '?')
    return model, stage, epoch, val_loss

def run_eval(ckpt_path, label, device):
    print("\n" + "=" * 60)
    print("[%s] Testing: %s" % (label, ckpt_path))
    print("=" * 60)

    if not os.path.exists(ckpt_path):
        print("  SKIP: checkpoint not found")
        return None

    # Load model
    model, stage, epoch, val_loss = load_model(ckpt_path, device)
    print("  stage=%s epoch=%s val_loss=%s" % (stage, epoch, val_loss))

    # Load metadata
    with open('/home/pp_a/hxh/pair_audit/image_metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)

    if QUERY_ID not in metadata:
        print("  SKIP: query not in metadata")
        return None

    query_info = metadata[QUERY_ID]
    query_artists = set(query_info.get('artist_tags', []))
    query_chars = set(query_info.get('character_tags', []))
    query_cpr = query_info.get('copyright_class', '')

    # Gallery
    np.random.seed(SEED)
    all_ids = list(metadata.keys())
    gallery_ids = [pid for pid in all_ids if pid != QUERY_ID]
    np.random.shuffle(gallery_ids)
    gallery_ids = gallery_ids[:GALLERY_SIZE]

    # Transform
    transform = transforms.Compose([
        transforms.Resize(400), transforms.CenterCrop(384), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def load_img(path):
        try:
            return transform(Image.open(path).convert('RGB'))
        except Exception:
            return torch.zeros(3, 384, 384)

    # Compute embeddings
    def compute_emb(ids):
        embs = np.zeros((len(ids), 512), dtype=np.float32)
        batch_imgs, batch_idx = [], []
        for i, pid in enumerate(ids):
            batch_imgs.append(load_img(metadata[pid]['path']))
            batch_idx.append(i)
            if len(batch_imgs) >= 64:
                with torch.no_grad():
                    emb = model(torch.stack(batch_imgs).to(device)).cpu().numpy()
                for j, idx in enumerate(batch_idx):
                    embs[idx] = emb[j]
                batch_imgs, batch_idx = [], []
        if batch_imgs:
            with torch.no_grad():
                emb = model(torch.stack(batch_imgs).to(device)).cpu().numpy()
            for j, idx in enumerate(batch_idx):
                embs[idx] = emb[j]
        return embs

    q_emb = compute_emb([QUERY_ID])
    g_emb = compute_emb(gallery_ids)

    # Normalize & search
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-8)
    g_emb = g_emb / (np.linalg.norm(g_emb, axis=1, keepdims=True) + 1e-8)
    sim = (q_emb @ g_emb.T)[0]
    top_idx = np.argsort(sim)[::-1][:10]

    same_artist = 0
    same_char = 0
    same_cpr = 0
    top_cos = []

    for g_idx in top_idx:
        pid = gallery_ids[g_idx]
        info = metadata[pid]
        top_cos.append(float(sim[g_idx]))
        if query_artists & set(info.get('artist_tags', [])):
            same_artist += 1
        if query_chars & set(info.get('character_tags', [])):
            same_char += 1
        if query_cpr and info.get('copyright_class') == query_cpr:
            same_cpr += 1

    result = {
        'timestamp': datetime.now().isoformat(),
        'label': label,
        'checkpoint': ckpt_path,
        'stage': stage,
        'epoch': epoch,
        'val_loss': val_loss,
        'query_artist': 'sugimori_ken',
        'query_character': 'sabrina_(pokemon)',
        'query_copyright': 'pokemon',
        'same_artist': same_artist,
        'same_character': same_char,
        'same_copyright': same_cpr,
        'top10_cos': top_cos,
    }

    print("  Artist: %d/10 | Character: %d/10 | Copyright: %d/10" % (same_artist, same_char, same_cpr))
    return result


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    results = []
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Checkpoint paths
    checkpoints = [
        ('stage_a', '/home/pp_a/hxh/style_refinement/checkpoints/best_stage_a.pth'),
        ('stage_b', '/home/pp_a/hxh/style_refinement/checkpoints_stage_b/best_stage_b.pth'),
    ]

    for label, path in checkpoints:
        result = run_eval(path, label, device)
        if result:
            results.append(result)

    # Also try to get current training progress
    for log_path, log_label in [
        ('/home/pp_a/hxh/style_refinement/train_full.log', 'stage_a_log'),
        ('/home/pp_a/hxh/style_refinement/train_stage_b.log', 'stage_b_log'),
    ]:
        if os.path.exists(log_path):
            with open(log_path) as f:
                content = f.read()
            # Find last batch line
            for line in content.split('\n')[::-1]:
                if 'loss=' in line and 'cos_ap=' in line:
                    results.append({'label': log_label, 'last_line': line.strip()})
                    break

    # Save
    out_path = os.path.join(RESULTS_DIR, 'eval_%s.json' % timestamp)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved to %s" % out_path)

    # Also update a "latest" symlink/copy
    latest_path = os.path.join(RESULTS_DIR, 'latest.json')
    with open(latest_path, 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
