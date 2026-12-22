#!/usr/bin/env python3
"""Prepare the official VFHQ-Test blind x4 pair and check the BasicVSR backbone."""
import argparse
from contextlib import ExitStack
from functools import cached_property
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import shlex
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile
from zlib import crc32

from relief import ENTRY_POINT, project_root

PROJECT = project_root()
WEIGHTS = PROJECT / "weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth"
LR = "Interval5_BlindLR_128x128_LANCZOS4_paper"
GT = "Interval1_512x512_LANCZOS4"


class Frames:
    """Index canonical clip/filename keys. A ZIP, when present, defines the roster."""

    def __init__(self, section, stem, stack):
        self.tree = section / stem
        archive = section / (stem + ".zip")
        self.zip = stack.enter_context(ZipFile(archive)) if archive.is_file() else None
        if self.zip is None and not self.tree.is_dir():
            raise FileNotFoundError(f"Missing both {archive} and {self.tree}")
        self.entries = {}
        if self.zip is not None:
            for info in self.zip.infolist():
                member = PurePosixPath(info.filename)
                if member.suffix.lower() != ".png" or not member.parts or any(
                    p.startswith(".") or p == "__MACOSX" for p in member.parts
                ):
                    continue
                if len(member.parts) != 3 or member.parts[0] != stem:
                    raise ValueError(f"Unexpected PNG path in {archive}: {member}")
                self.add(member.parts[1], member.name, info)
        else:
            for folder in self.tree.iterdir():
                if folder.is_dir() and not folder.name.startswith((".", "__MACOSX")):
                    for path in folder.iterdir():
                        if path.suffix.lower() == ".png" and not path.name.startswith("."):
                            self.add(folder.name, path.name, None)
        if not self.entries:
            raise ValueError(f"No clip frames found for {self.tree}")

    def add(self, clip, name, info):
        if not re.fullmatch(r"[A-Za-z0-9_+.\-]+", clip) or clip in {".", ".."}:
            raise ValueError(f"Invalid clip ID: {clip}")
        if not re.fullmatch(r"[0-9]+\.png", name, re.IGNORECASE):
            raise ValueError(f"Expected numeric PNG frame name: {clip}/{name}")
        if (clip, name) in self.entries:
            raise ValueError(f"Duplicate frame: {clip}/{name}")
        self.entries[clip, name] = info

    @cached_property
    def frame_ids(self):
        result = {}
        for clip, name in self.entries:
            result.setdefault(clip, []).append(int(Path(name).stem))
        return {clip: tuple(sorted(ids)) for clip, ids in result.items()}

    def prepare_frame(self, key, path, size, existing):
        from PIL import Image

        original = self.tree.joinpath(*key)
        info = self.entries[key]
        if original.is_file():
            data = original.read_bytes()
            if info and (len(data) != info.file_size or crc32(data) != info.CRC):
                raise ValueError(f"Extracted frame differs from the ZIP: {original}")
        else:
            if info is None:
                raise FileNotFoundError(original)
            data = self.zip.read(info)
        with Image.open(BytesIO(data)) as im:
            if im.format != "PNG" or im.size != (size, size) or im.mode not in ("RGB", "L"):
                raise ValueError(f"{original}: expected {size}x{size} RGB/grayscale PNG, got {im.size}, {im.mode}")
            im.verify()
        if existing:
            if not path.is_file():
                raise FileNotFoundError(f"Missing prepared frame: {path}. Use a new --out.")
            if not (original.is_file() and path.samefile(original)) and path.read_bytes() != data:
                raise ValueError(f"Prepared frame differs: {path}. Use a new --out.")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if original.is_file():
                path.symlink_to(original)
            else:
                path.write_bytes(data)


def build_or_check(target, lr, gt, model, device, existing):
    import torch
    from relief.data.video_data import create_manifest, load_samples, read_sample

    missing = lr.entries.keys() - gt.entries.keys()
    if missing:
        clip, name = min(missing)
        raise ValueError(f"{len(missing)} LR frames have no same-name GT, e.g. {clip}/{name}")
    for key in sorted(lr.entries):
        lr.prepare_frame(key, target.joinpath("lr", *key), 128, existing)
        gt.prepare_frame(key, target.joinpath("gt", *key), 512, existing)
    manifest = target / "manifest.csv"
    if not existing:
        create_manifest("vfhq", target / "lr", manifest, "blind4", hr_root=target / "gt")
    samples = load_samples(manifest)
    if {s.clip for s in samples} != set(lr.frame_ids) or len(samples) != len(lr.frame_ids):
        raise ValueError(f"Clip roster mismatch: {manifest}")
    for s in samples:
        if ((s.dataset, s.split, s.protocol) != ("vfhq-test", "test", "blind4")
                or s.lr.resolve() != target / "lr" / s.clip or s.hr is None
                or s.hr.resolve() != target / "gt" / s.clip
                or s.frame_ids != lr.frame_ids[s.clip] or tuple(s.hr_files) != s.frame_ids):
            raise ValueError(f"Manifest mismatch for {s.clip}. Use a new --out.")
    video, _, ids = read_sample(samples[0], need_hr=True, length=2)
    with torch.inference_mode():
        prediction = model(torch.from_numpy(video).unsqueeze(0).to(device))
    if tuple(prediction.shape) != (1, 2, 3, 512, 512) or not prediction.isfinite().all().item():
        raise ValueError("BasicVSR failed its x4 forward check on two real LR frames")
    print(f"Checked {len(samples)} clips, {len(lr.entries)} LR/GT pairs; split=test, protocol=blind4.")
    print(f"Forward OK: {samples[0].clip}, frame IDs {list(ids)}, output {tuple(prediction.shape)}.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=PROJECT / "data/VFHQ-Test")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--out", type=Path, help="default: DATA_ROOT/prepared_blind4")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--train-manifest", type=Path, help="also run the project's full-training checks on independent AU data")
    args = p.parse_args()
    root = args.data_root.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    out = (args.out or root / "prepared_blind4").resolve()
    if out.exists() and not (out / "manifest.csv").is_file():
        raise ValueError(f"{out} already exists without a prepared manifest. Choose a new --out.")

    import torch
    from relief.core.basicvsr_backbone import load_basicvsr

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check the PyTorch CUDA build and NVIDIA driver, or use --device cpu.")
        gpu = torch.cuda.get_device_properties(0)
        print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB")
    model = load_basicvsr(weights, device=args.device, backend="upstream")
    print(f"Loaded BasicVSR: {weights}")
    if args.train_manifest:
        from relief.training.train_relief import validate_full
        from relief.data.video_data import load_samples
        train_manifest = args.train_manifest.resolve(strict=True)
        if not any(s.split == "train" for s in load_samples(train_manifest)):
            raise ValueError("--train-manifest contains no training split. Supply independent AU-labeled training clips.")
        validate_full(SimpleNamespace(manifest=train_manifest, base=weights,
                                      pretrained=None, folds=3, calibrate=False))
        print("Independent AU manifest passed the full trainer's default input checks (3 folds).")

    with ExitStack() as stack:
        lr = Frames(root / "Blind-LR", LR, stack)
        gt = Frames(root / "GT", GT, stack)
        if out.exists():
            build_or_check(out, lr, gt, model, args.device, existing=True)
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out.parent) as folder:
                target = Path(folder) / "prepared"
                build_or_check(target, lr, gt, model, args.device, existing=False)
                target.rename(out)

    print(f"Baseline test manifest: {out / 'manifest.csv'}")
    if not args.train_manifest:
        print("Full ReLiEF training still needs an independent training manifest with frame-level AU labels.")
    print("Next baseline command (not executed):")
    command = [sys.executable, ENTRY_POINT, "basicvsr_run", "infer",
               out / "manifest.csv", out.parent / "basicvsr_blind4_run", "--base", weights,
               "--backend", "upstream", "--mode", "base", "--split", "test", "--frames", "7",
               "--device", args.device]
    print(shlex.join(map(str, command)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, BadZipFile) as e:
        sys.exit(f"Preparation failed: {e}")
