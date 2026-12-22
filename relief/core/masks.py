"""Build fixed x4 mouth, brow/eye, and evaluation masks from a supplied LR track.

The 68 iBUG points must use zero-based (x,y) pixel-center coordinates in the
aligned LR input, one valid set per frame. Coordinate u maps to 4*(u+.5)-.5.
Each feature is a convex hull with a rounded border of 4% of interocular
distance (at least 0.5 LR pixels). The two brows and eyes are drawn separately.
Selector maps are Gaussian-feathered with sigma of 2.5% of interocular distance
(at least 0.25 LR pixels). A brow evaluation cell is eligible when at least
8 of its 16 HR pixel centers fall inside either *unfeathered eyebrow* support.
Fix these conventions on development data before comparison across methods.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class DegenerateFeature(ValueError):
    """Indexed landmarks do not span even a line segment for a regional mask."""


def _hull(points):
    coords = sorted(set(map(tuple, points)))
    if len(coords) < 2:
        raise DegenerateFeature("facial feature contains fewer than two distinct landmarks")

    def chain(sequence):
        result = []
        for x, y in sequence:
            while len(result) >= 2:
                ax, ay = result[-2]
                bx, by = result[-1]
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0:
                    break
                result.pop()
            result.append((x, y))
        return result

    return chain(coords)[:-1] + chain(reversed(coords))[:-1]


def _draw_feature(draw, xy, radius):
    hull = _hull(xy)
    if len(hull) >= 3:
        draw.polygon(hull, fill=255)
    draw.line(hull + [hull[0]], fill=255, width=2 * radius + 1)
    for x, y in hull:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)


def _soft(mask, sigma):
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32) / 255


def build_masks(points, height, width):
    """Return mouth, brow/eye soft maps and a brow-only x4-grid evaluation mask."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (68, 2) or not len(points):
        raise ValueError("expected T,68,2 landmark array in iBUG order")
    if not np.isfinite(points).all():
        raise ValueError("track includes missing or non-finite landmarks")
    if (points < 0).any() or (points > np.array([width - 1, height - 1])).any():
        raise ValueError("landmarks must belong to the aligned LR crop, in native LR pixels")
    size = (width * 4, height * 4)
    soft_mouth = np.empty((len(points), 1, size[1], size[0]), dtype=np.float32)
    soft_brows_eyes = np.empty_like(soft_mouth)
    brow_cells = np.empty((len(points), height, width), dtype=np.bool_)
    for t, face in enumerate(points):
        left_eye, right_eye = face[36:42], face[42:48]
        iod = float(np.linalg.norm(left_eye.mean(axis=0) - right_eye.mean(axis=0)))
        if iod < 1:
            raise ValueError(f"invalid interocular distance in LR frame {t}")
        radius = max(2, int(np.floor(0.04 * 4 * iod + 0.5)))
        sigma = max(1.0, 0.025 * 4 * iod)
        # Round half up on the HR grid after the pixel-center transformation.
        xy = np.floor((face + 0.5) * 4).astype(int).tolist()
        brow = Image.new("L", size, 0)
        draw = ImageDraw.Draw(brow)
        for subset in (xy[17:22], xy[22:27]):
            _draw_feature(draw, subset, radius)
        brow_pixels = np.asarray(brow) > 0
        brow_cells[t] = brow_pixels.reshape(height, 4, width, 4).sum(axis=(1, 3)) >= 8
        for subset in (xy[36:42], xy[42:48]):
            _draw_feature(draw, subset, radius)
        soft_brows_eyes[t, 0] = _soft(brow, sigma)
        mouth = Image.new("L", size, 0)
        _draw_feature(ImageDraw.Draw(mouth), xy[48:60], radius)
        soft_mouth[t, 0] = _soft(mouth, sigma)
    return soft_mouth, soft_brows_eyes, brow_cells


def save_masks(landmarks, lr, out):
    if out.exists():
        raise FileExistsError(out)
    clip = np.load(lr, mmap_mode="r", allow_pickle=False)
    if clip.ndim != 4 or clip.shape[1] != 3:
        raise ValueError("expected T,3,h,w native LR clip")
    points = np.load(landmarks, allow_pickle=False)
    if len(points) != len(clip):
        raise ValueError("landmark and LR clip lengths differ")
    masks = build_masks(points, *clip.shape[-2:])
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        ready = Path(temp) / "masks"
        ready.mkdir()
        for name, data in zip(("mouth", "brow_mask", "brow"), masks):
            np.save(ready / (name + ".npy"), data)
        ready.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--lr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    save_masks(args.landmarks, args.lr, args.out)
