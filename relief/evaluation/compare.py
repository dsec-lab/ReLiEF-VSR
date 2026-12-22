"""Paired comparison of aligned, controlled x4 RGB restorations.

Use one manifest per split and degradation. Paths are relative to its location.
The caller is responsible for using the same LR track, timestamps, and grid.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def read_manifest(path):
    groups = defaultdict(dict)
    methods = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = ("subject", "clip", "method", "hr", "output")
        if not set(required) <= set(reader.fieldnames or []):
            raise ValueError(f"manifest requires columns {required}")
        for number, row in enumerate(reader, 2):
            if None in row or not all((row.get(field) or "").strip() for field in required):
                raise ValueError(f"missing value in manifest row {number}")
            subject, clip, method = (row[field].strip() for field in required[:3])
            group = groups[subject, clip]
            if method in group:
                raise ValueError(f"duplicate method {method} for {(subject, clip)}")
            paths = []
            for field in ("hr", "output", "brow"):
                value = (row.get(field) or "").strip()
                paths.append((path.parent / value).resolve() if value else None)
            group[method] = paths
            methods[method] = None
    if len(methods) < 2:
        raise ValueError("at least two methods are required")
    for key, group in groups.items():
        if group.keys() != methods.keys():
            raise ValueError(f"missing paired methods for {key}: {methods.keys() - group.keys()}")
        if len({(paths[0], paths[2]) for paths in group.values()}) != 1:
            raise ValueError(f"methods must share the same HR and brow files for {key}")
    return groups, list(methods)


def load_clip(path):
    video = np.load(path, mmap_mode="r", allow_pickle=False)
    if (video.ndim != 4 or video.shape[1] != 3 or min(video.shape) == 0
            or video.shape[2] % 4 or video.shape[3] % 4):
        raise ValueError(f"expected T,3,H,W on the x4 grid: {path}")
    if not np.issubdtype(video.dtype, np.floating):
        raise ValueError(f"expected normalized floating-point RGB: {path}")
    if any(not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1
           for frame in video):
        raise ValueError(f"invalid normalized RGB values: {path}")
    return video


def psnr(mse):
    return -10.0 * math.log10(mse) if mse else math.inf


def measure(ref, restored, mask):
    if ref.shape != restored.shape:
        raise ValueError("restoration and reference clip shapes differ")
    frames, channels, height, width = ref.shape
    if mask is not None and (mask.dtype != np.bool_ or mask.shape != (frames, height // 4, width // 4)):
        raise ValueError("expected boolean brow mask on the T,H/4,W/4 grid")
    square_sum = 0.0
    frame_errors = []
    for idx, frame in enumerate(ref):
        error = np.subtract(restored[idx], frame, dtype=np.float64)
        square_sum += np.square(error).sum()
        if mask is None or not mask[idx].any():
            continue
        # Contrast is linear: the contrast of the difference equals the difference of contrasts.
        cells = error.reshape(channels, height // 4, 4, width // 4, 4)
        dx = cells[..., :2].mean(axis=(2, 4)) - cells[..., 2:].mean(axis=(2, 4))
        dy = cells[:, :, :2].mean(axis=(2, 4)) - cells[:, :, 2:].mean(axis=(2, 4))
        frame_errors.append(np.abs(np.stack((dx, dy))[:, :, mask[idx]]).mean())
    mse = square_sum / ref.size
    return dict(frames=frames, brow_frames=len(frame_errors),
                brow_cells=int(mask.sum()) if mask is not None else 0,
                mse_rgb=mse, psnr_rgb_db=psnr(mse),
                brow_error=float(np.mean(frame_errors)) if frame_errors else None)


def summarize(rows):
    by_subject = defaultdict(list)
    by_method = defaultdict(list)
    subjects = []
    summary = []
    for row in rows:
        by_subject[row["subject"], row["method"]].append(row)
    for (subject, method), clips in by_subject.items():
        brow = [row["brow_error"] for row in clips if row["brow_error"] is not None]
        mse = np.mean([row["mse_rgb"] for row in clips])
        entry = dict(subject=subject, method=method, clips=len(clips), brow_clips=len(brow),
                     mse_rgb=mse, psnr_of_mean_mse_db=psnr(mse),
                     brow_error=np.mean(brow) if brow else None)
        subjects.append(entry)
        by_method[method].append(entry)
    for method, data in by_method.items():
        brow = [row["brow_error"] for row in data if row["brow_error"] is not None]
        mse = np.mean([row["mse_rgb"] for row in data])
        summary.append(dict(method=method, subjects=len(data), brow_subjects=len(brow),
                            mse_rgb=mse, psnr_of_mean_mse_db=psnr(mse),
                            brow_error=np.mean(brow) if brow else None))
    return subjects, summary


def paired_plot(subjects, methods, destination, unit='subject'):
    from matplotlib.figure import Figure

    metrics = [("mse_rgb", "RGB mean squared error")]
    if any(row["brow_error"] is not None for row in subjects):
        metrics.append(("brow_error", "Brow contrast error"))
    fig = Figure(figsize=(max(4, 1.25 * len(methods)) * len(metrics), 3.9),
                 layout="constrained")
    axes = fig.subplots(1, len(metrics), squeeze=False)[0]
    for (metric, title), ax in zip(metrics, axes):
        by_subject = defaultdict(dict)
        for row in subjects:
            if row[metric] is not None:
                by_subject[row["subject"]][row["method"]] = row[metric]
        values = [[group[method] for method in methods] for group in by_subject.values()]
        for line in values:
            ax.plot(methods, line, "o-", color="#347799", alpha=0.48, markersize=4)
        ax.plot(methods, np.mean(values, axis=0), "D--", color="#172f40", label=f"{unit.capitalize()} mean")
        ax.set_ylabel(title + " (lower is better)")
        ax.set_title(f"{len(values)} paired {unit}s")
        ax.tick_params(axis="x", labelrotation=30)
        ax.legend(frameon=False)
    fig.savefig(destination)


def frames_plot(group, methods, frame_spec, destination):
    from matplotlib.figure import Figure

    indices = [int(value) for value in frame_spec.split(",")]
    first = group[methods[0]]
    paths = [first[0]] + [group[name][1] for name in methods]
    fig = Figure(figsize=(2.35 * len(paths), 2.35 * len(indices)), layout="constrained")
    axes = fig.subplots(len(indices), len(paths), squeeze=False)
    for col, (name, path) in enumerate(zip(["HR reference"] + methods, paths)):
        video = np.load(path, mmap_mode="r", allow_pickle=False)
        for i, index in enumerate(indices):
            if not 0 <= index < len(video):
                raise ValueError(f"frame {index} outside clip of length {len(video)}")
            ax = axes[i, col]
            ax.imshow(video[index].transpose(1, 2, 0), interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{name} | frame {index}")
    fig.savefig(destination, dpi=160)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(manifest, destination, frames=None):
    """Compute paired scores; write a complete report to a new directory."""
    if destination.exists():
        raise ValueError(f"output directory already exists: {destination}")
    groups, methods = read_manifest(manifest)
    rows = []
    for (subject, clip), group in groups.items():
        hr_path, _, brow_path = group[methods[0]]
        ref = load_clip(hr_path)
        mask = np.load(brow_path, mmap_mode="r", allow_pickle=False) if brow_path else None
        for method in methods:
            output = load_clip(group[method][1])
            metrics = measure(ref, output, mask)
            rows.append(dict(subject=subject, clip=clip, method=method, **metrics))
    subjects, summary = summarize(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        ready = Path(work) / "report"
        ready.mkdir()
        write_table(ready / "clips.csv", rows)
        write_table(ready / "subjects.csv", subjects)
        write_table(ready / "summary.csv", summary)
        paired_plot(subjects, methods, ready / "paired.pdf")
        if frames is not None:
            key = tuple(frames[:2])
            if key not in groups:
                raise ValueError(f"unknown subject and clip {key}")
            frames_plot(groups[key], methods, frames[2], ready / "frames.pdf")
        ready.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path, help="new output directory")
    parser.add_argument("--frames", nargs=3, metavar=("SUBJECT", "CLIP", "INDICES"),
                        help="plot a matched frame grid, e.g. S01 clip01 0,7,15")
    args = parser.parse_args()
    compare(args.manifest, args.destination, args.frames)
