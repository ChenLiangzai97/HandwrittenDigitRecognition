from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps
import torch

from common import load

cached_model = lru_cache(maxsize=8)(load)


def preprocess(image):
    """Accept either polarity and center the ink by its center of mass."""
    rgba = image.convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    if np.median(np.asarray(gray)[0]) > 127:
        gray = ImageOps.invert(gray)
    bounds = gray.point(lambda p: 255 if p > 32 else 0).getbbox()
    if not bounds:
        return None
    ink = ImageOps.contain(gray.crop(bounds), (20, 20), Image.Resampling.LANCZOS)
    weights = np.asarray(ink, dtype=float)
    if not weights.sum():
        return None
    y, x = np.indices(weights.shape)
    def offset(coords, size):
        return min(28 - size, max(0, round(13.5 - np.average(coords, weights=weights))))
    canvas = Image.new("L", (28, 28))
    canvas.paste(ink, (offset(x, ink.width), offset(y, ink.height)))
    return canvas


@torch.inference_mode()
def predict(image, paths):
    preview = preprocess(image) if image is not None else None
    if preview is None:
        return None, []
    x = torch.tensor(np.array(preview), dtype=torch.float32)[None, None] / 255
    scores = [cached_model(path)(x).softmax(1)[0].tolist() for path in paths]
    return preview, scores
