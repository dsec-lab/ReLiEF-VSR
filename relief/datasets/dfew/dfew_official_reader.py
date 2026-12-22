"""Evaluate released DFEW seven-class MC3/R3D checkpoints on matching image conditions.

Backend: torchvision MC3-18 / R3D-18, as in jiangxingxun/DFEW,
DataDistributedParallel/libs/Performer.py. The scratch-reader evaluation uses
16 chronological endpoint-uniform frame samples (cycling short clips), 112px
Pillow bilinear RGB and unit-range intensities, without ImageNet normalization.
"""
import argparse
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torchvision.models.video import mc3_18, r3d_18

from relief.datasets.dfew.dfew_expression import load_manifest, score_frozen


ARCHS = {"mc3_18": mc3_18, "r3d_18": r3d_18}


def author_indices(length, count):
    if not (length > 0 and count > 0):
        raise ValueError("Expected positive clip length and frame count")
    total = length * ((count + length - 1) // length)
    return tuple(int(i % length) for i in np.linspace(0, total-1, count).astype(int))


def path_folds(path):
    return {int(match) for match in re.findall(r"(?:fold|set)[-_ ]*0*([1-5])(?![0-9])",
                                               str(path), re.IGNORECASE)}


def files(root):
    if not root.is_dir():
        raise ValueError(f"{root} is not a weight directory")
    return sorted(p for p in root.rglob("*") if p.is_file()
                  and p.name.lower().endswith((".pth", ".pt", ".pth.tar", ".ckpt")))


def select_path(args, fold):
    if args.checkpoint:
        return args.checkpoint
    root = args.weights_root
    candidates = []
    for path in files(root):
        names = str(path).lower()
        if args.arch not in names:
            continue
        hints = path_folds(path.relative_to(root)) or path_folds(root.name)
        if hints == {fold}:
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Expected one {args.arch} fold-{fold} checkpoint in {root}, found {candidates}. "
                         "Use inspect; choose the released fold-specific weight, then use --checkpoint PATH "
                         "and --checkpoint-fold N if the release does not encode its fold in the path.")
    return candidates[0]


class VideoReader(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, video):
        return self.network(video.transpose(1, 2).contiguous())


def load_model(path, arch, fold, declared_fold):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path}: expected a model state dictionary or a dictionary containing one")
    hints = path_folds(path)
    if declared_fold is not None:
        hints.add(declared_fold)
    for field in ("fold_idx", "fold"):
        if field in checkpoint:
            hints.add(int(checkpoint[field]))
    if hints != {fold}:
        raise ValueError(f"{path}: fold evidence {sorted(hints)}; manifest fold {fold}. "
                         "For an untagged known-fold file use --checkpoint-fold N.")
    keys = [k for k in ("model_state_dict", "state_dict") if k in checkpoint]
    if len(keys) > 1:
        raise ValueError(f"{path}: ambiguous state dictionaries {keys}")
    state = checkpoint[keys[0]] if keys else checkpoint
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"{path}: no supported tensor state dictionary; available top-level keys: "
                         f"{list(checkpoint)[:12]}")
    if all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    net = ARCHS[arch](weights=None, num_classes=7)
    net.load_state_dict(state, strict=True)
    return VideoReader(net).eval(), checkpoint.get("epo"), keys[0] if keys else "direct"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    inspect = commands.add_parser("inspect", help="list available files and fold tags")
    inspect.add_argument("weights_root", type=Path)
    score = commands.add_parser("score")
    score.add_argument("manifest", type=Path)
    score.add_argument("restored", type=Path)
    score.add_argument("out", type=Path)
    score.add_argument("--arch", choices=sorted(ARCHS), default="mc3_18")
    group = score.add_mutually_exclusive_group(required=True)
    group.add_argument("--weights-root", type=Path)
    group.add_argument("--checkpoint", type=Path)
    score.add_argument("--checkpoint-fold", type=int, choices=range(1, 6),
                       help="fold documented for an explicitly provided untagged checkpoint")
    score.add_argument("--device", default="cuda")
    score.add_argument("--workers", type=int, default=2)
    score.add_argument("--batch-size", type=int, default=4)
    score.add_argument("--condition", action="append", default=[], help="extra matched RGB8 condition NAME=DIR")
    args = parser.parse_args()
    if args.action == "inspect":
        paths = files(args.weights_root)
        for p in paths:
            print(f"{p}\tfold_tags={sorted(path_folds(p))}")
        print(f"{len(paths)} checkpoint(s)")
        return
    if args.checkpoint_fold is not None and args.checkpoint is None:
        parser.error("--checkpoint-fold can only document an explicitly supplied checkpoint")
    fold = load_manifest(args.manifest)[0].fold
    args.checkpoint = select_path(args, fold)
    net, epoch, key = load_model(args.checkpoint, args.arch, fold, args.checkpoint_fold)
    print(f"reader={args.arch} fold={fold} weights={args.checkpoint} field={key}", flush=True)
    training = dict(architecture=args.arch, source="https://github.com/jiangxingxun/DFEW",
                    fold=fold,
                    protocol="DFEW scratch reader; 16 cyclic/endpoint-uniform frames; 112x112 bilinear RGB [0,1]")
    score_frozen(args, net, frames=16, method=f"DFEW-released-{args.arch}-scratch",
                 training_meta=training, selected_epoch=epoch, index_fn=author_indices, image_size=112)


if __name__ == "__main__":
    main()
