"""
artstyle_encoder — ArcFace-based anime art style similarity.

Usage:
    from artstyle_encoder import StyleEncoder

    encoder = StyleEncoder()

    # Extract style embedding (512-dim)
    embedding = encoder.encode("image.webp")

    # Compute similarity between two images
    sim = encoder.similarity("a.webp", "b.webp")

    # Search similar images from a gallery
    results = encoder.search("query.webp", ["a.webp", "b.webp", ...], top_k=10)
"""

from .encoder import StyleEncoder
