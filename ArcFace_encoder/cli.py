#!/usr/bin/env python3
"""
Command-line tool for anime art style similarity.

Usage:
    # Compare two images
    python cli.py compare a.webp b.webp

    # Find similar images in a directory
    python cli.py search query.webp gallery_dir/ --top 10

    # Extract embedding to file
    python cli.py extract image.webp --output emb.npy

    # Batch extract a directory
    python cli.py batch input_dir/ --output embeddings.npy --paths paths.txt

    # Classify copyright tag
    python cli.py classify image.webp --top 5
"""

import argparse
import sys
import json
from pathlib import Path
import numpy as np

from encoder import StyleEncoder


def cmd_compare(args):
    encoder = StyleEncoder(device=args.device)
    sim = encoder.similarity(args.image_a, args.image_b)
    print(f"Similarity: {sim:.4f}")


def cmd_search(args):
    encoder = StyleEncoder(device=args.device)
    gallery = sorted(Path(args.gallery).glob("*"))
    gallery = [str(p) for p in gallery if p.suffix.lower() in (".webp", ".jpg", ".jpeg", ".png")]

    if not gallery:
        print("No images found in gallery.", file=sys.stderr)
        sys.exit(1)

    print(f"Searching among {len(gallery)} images...")
    results = encoder.search(args.query, gallery, top_k=args.top)

    for rank, (idx, score) in enumerate(results, 1):
        print(f"  #{rank} [{score:.4f}] {gallery[idx]}")


def cmd_extract(args):
    encoder = StyleEncoder(device=args.device)
    emb = encoder.encode(args.image)
    np.save(args.output, emb)
    print(f"Embedding saved to {args.output}  (shape: {emb.shape})")


def cmd_batch(args):
    encoder = StyleEncoder(device=args.device)
    input_dir = Path(args.input)
    paths = sorted(input_dir.glob("*"))
    paths = [str(p) for p in paths if p.suffix.lower() in (".webp", ".jpg", ".jpeg", ".png")]

    if not paths:
        print("No images found.", file=sys.stderr)
        sys.exit(1)

    print(f"Extracting {len(paths)} images...")
    embeddings = encoder.encode_batch(paths)

    np.save(args.output, embeddings)
    with open(args.paths, "w") as f:
        for p in paths:
            f.write(p + "\n")

    print(f"Embeddings: {args.output}  (shape: {embeddings.shape})")
    print(f"Paths: {args.paths}")


def cmd_classify(args):
    encoder = StyleEncoder(device=args.device)
    results = encoder.classify(args.image, top_k=args.top)

    print(f"Predictions for {args.image}:")
    for tag, conf in results:
        print(f"  {tag:30s} {conf:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Anime art style similarity encoder")
    parser.add_argument("--device", default="cuda", help="Device: cuda or cpu")
    sub = parser.add_subparsers(dest="command")

    # compare
    p = sub.add_parser("compare", help="Compare two images")
    p.add_argument("image_a")
    p.add_argument("image_b")
    p.set_defaults(func=cmd_compare)

    # search
    p = sub.add_parser("search", help="Search similar images")
    p.add_argument("query")
    p.add_argument("gallery")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_search)

    # extract
    p = sub.add_parser("extract", help="Extract single embedding")
    p.add_argument("image")
    p.add_argument("--output", "-o", default="embedding.npy")
    p.set_defaults(func=cmd_extract)

    # batch
    p = sub.add_parser("batch", help="Batch extract directory")
    p.add_argument("input")
    p.add_argument("--output", "-o", default="embeddings.npy")
    p.add_argument("--paths", "-p", default="paths.txt")
    p.set_defaults(func=cmd_batch)

    # classify
    p = sub.add_parser("classify", help="Predict copyright tags")
    p.add_argument("image")
    p.add_argument("--top", type=int, default=5)
    p.set_defaults(func=cmd_classify)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
